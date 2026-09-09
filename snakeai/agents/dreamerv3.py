"""DreamerV3 — aprende um modelo do mundo e treina o ator **dentro** dele.

O que o separa dos outros oito
------------------------------
AlphaZero e MuZero também têm modelo, mas o usam para **buscar no momento de jogar**: a
qualidade da ação vem de gastar computação em tempo de inferência. O Dreamer não busca
nada quando age — a rede olha o estado latente e escolhe. O modelo serve para **treinar**:
o ator aprende em rollouts imaginados, e o ambiente real só entrega dados e a medição.

Isso tem uma consequência que importa para a arena: o número do Dreamer na curva é o número
da política pura, sem asterisco. Já AlphaZero e MuZero aparecem na curva pela rede pura e a
versão com busca vai numa coluna à parte, porque busca é computação extra de inferência —
a mesma regra que mantém o filtro de flood-fill fora da curva.

O laço, em cinco passos
-----------------------
1. **Coleta.** Anda no ambiente com o ator, mantendo `(h, z)` por ambiente entre chamadas,
   e grava a sequência.
2. **Modelo.** Amostra `B` sequências de `T` passos, desenrola o RSSM, e treina
   reconstrução + recompensa + continuação + máscara + KL balanceada.
3. **Sonho.** Dos `B×T` estados posteriores, imagina `H` passos com o **prior** — sem
   observação nenhuma, que é o teste real de se o modelo aprendeu.
4. **Ator e crítico.** Retornos λ dentro do sonho; o ator por REINFORCE com retorno
   normalizado por percentis; o crítico em two-hot com alvo do próprio retorno.
5. Repete.

Três detalhes que decidem entre funcionar e não funcionar
---------------------------------------------------------
**KL balanceada.** A KL entre prior e posterior é otimizada com pesos diferentes nas duas
direções: 0,5 para aproximar o prior do posterior (o modelo aprende a prever) e 0,1 para
aproximar o posterior do prior (o encoder não guarda detalhe irrelevante). Um peso só nas
duas direções faz o posterior colapsar no prior e o modelo virar constante.

**Free bits.** A KL só entra na perda acima de 1 nat — **elemento a elemento**, e não na
média. Sem isso o termo de KL domina no começo, quando reconstruir ainda é difícil, e o
latente colapsa antes de aprender nada; e clipando a média o piso simplesmente não morde,
porque basta um punhado de elementos acima de 1 nat para carregar a média inteira.

**Normalização do retorno por percentis.** A escala do retorno em Snake muda de ~1 para ~50
ao longo do treino. O ator divide a vantagem por `percentil(95) − percentil(5)` do retorno,
com média móvel — não pela variância, que é sensível a cauda. É o que faz um único
`ent_coef` servir do começo ao fim.

Custo
-----
É o mais caro dos nove por passo de ambiente: cada passo de treino desenrola o RSSM `T`
vezes e imagina `H` vezes. O `iterate()` reporta `train_ratio` — transições revisitadas por
passo de ambiente — porque essa é a variável que decide se o Dreamer está sendo eficiente
em dados ou só devagar.

A primeira execução de 5 M respondeu essa pergunta: com `train_ratio = 4` o agente fechou em
**36,98**, e a curva de avaliação subia em linha reta até o último ponto (33,9 → 36,4 →
36,98). Uma curva que não dobra no fim do orçamento não terminou de aprender — ficou sem
atualizações. A autópsia inteira, com os seis desvios do canônico que ela encontrou, está em
`docs/DREAMERV3.md`.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from ..env.vec_snake import N_ACTIONS, N_CHANNELS, VecSnake
from ..memory.sequencia import SequenceBuffer
from ..nets.dreamer import (PRESETS_DREAMER, CelulaRecorrente, amostra_straight_through,
                            bins_simetricos, build_ator, build_cabeca_mascara,
                            build_cabecas, build_critico, build_decoder, build_encoder,
                            build_entrada_gru,
                            build_rssm_post, build_rssm_prior, de_two_hot,
                            erro_de_reconstrucao, symexp, symlog, two_hot, unimix,
                            unimix_acoes)
from ..otimizadores import cria_otimizador
from .base import AgentBase, BaseConfig

__all__ = ["DreamerV3Config", "DreamerV3", "PoliticaRecorrente"]


def _percentil(x, q):
    """Percentil por ordenação. Sem dependência extra, e exato para o tamanho daqui.

    Percentis, e não desvio padrão: a distribuição de retorno em Snake tem cauda longa
    (um episódio que come 40 vezes convive com dezenas que morrem em 5 passos), e o desvio
    padrão dessa distribuição é dominado pela cauda.
    """
    plano = tf.sort(tf.reshape(x, [-1]))
    n = tf.cast(tf.shape(plano)[0], tf.float32)
    i = tf.cast(tf.clip_by_value(q / 100.0 * (n - 1.0), 0.0, n - 1.0), tf.int32)
    return plano[i]


class PoliticaRecorrente:
    """A política do Dreamer no formato que `snakeai.eval` consome, **com memória**.

    O `keras_policy` padrão assume uma rede sem estado: recebe `obs`, devolve logits. O
    Dreamer age sobre `(h, z)`, que dependem de toda a história do episódio. Avaliá-lo sem
    a recorrência não daria erro — daria um número **mais baixo**, e a conclusão "modelo do
    mundo não funciona aqui" viria de um defeito da medição, não do algoritmo.

    O contrato entre esta classe e `evaluate` tem duas metades:

    * `__call__(obs, mask)` avança o latente e devolve logits;
    * `apos_passo(acoes, done)` recebe o que de fato aconteceu — a ação escolhida (que
      pode ter passado pelo filtro de segurança e não ser o argmax) e onde o episódio
      terminou, para zerar o latente ali.

    Sem a segunda metade, o latente atravessaria a morte da cobra e carregaria o estado de
    uma partida para dentro da próxima.
    """

    def __init__(self, agente):
        self.ag = agente
        self.n = None
        #: O mesmo grafo da coleta. A avaliação são 1.000 episódios de centenas de passos
        #: cada; em eager, o custo é dominado pelo despacho e o protocolo oficial demora
        #: mais que um pedaço do treino.
        self._grafo = tf.function(agente._passo_de_politica, reduce_retracing=True)

    def _garante(self, n):
        if self.n != n:
            self.n = n
            self.h = tf.zeros([n, self.ag.deter])
            self.z = tf.zeros([n, self.ag.dim_z])
            self.a = np.zeros(n, np.int32)
            self.first = np.ones(n, bool)

    def __call__(self, obs, mask):
        self._garante(obs.shape[0])
        _, h, z = self._grafo(
            self.h, self.z, tf.one_hot(self.a, N_ACTIONS),
            tf.convert_to_tensor(self.first),
            tf.convert_to_tensor(obs, tf.float32), tf.convert_to_tensor(mask))
        self.h, self.z, self.first = h, z, np.zeros(self.n, bool)
        # o mesmo `unimix_acoes` da coleta e do sonho: a mistura é uniforme sobre as ações
        # legais, então ela **não** muda o `argmax` e o número da avaliação gulosa continua
        # o mesmo — o que muda é que as três políticas do agente passam a ser a mesma função
        return unimix_acoes(self.ag.ator(tf.concat([h, z], axis=-1), training=False),
                            tf.convert_to_tensor(mask), self.ag.cfg.unimix).numpy()

    def apos_passo(self, acoes, done):
        self.a = np.asarray(acoes, np.int32)
        self.first = np.asarray(done, bool)

    def reiniciar(self):
        """Esvazia o latente. `snakeai.eval.evaluate` chama isto na entrada.

        `_garante` só zerava o estado quando o **tamanho** do lote mudava, e o veredito roda
        três avaliações seguidas com o mesmo objeto de política e o mesmo número de
        ambientes: da segunda em diante, o primeiro episódio começava com `(h, z)` do último
        episódio da avaliação anterior.
        """
        self.n = None


@dataclass
class DreamerV3Config(BaseConfig):
    preset: str = "dreamer_small"
    #: 256, e não 64. A razão de treino é derivada (ver `train_ratio`), então subir os
    #: ambientes **não** muda quantas transições cada passo de ambiente compra — muda
    #: quantas chamadas de modelo a coleta faz para produzir os mesmos 5 M passos, que é
    #: onde a GPU ficava ociosa (§2.12 do `REVISAO_ALGORITMOS.md`).
    num_envs: int = 256

    #: Sequências por lote e comprimento de cada uma.
    batch_size: int = 16
    seq_len: int = 32

    #: Capacidade da memória, **por ambiente**. O que importa é o produto: 256 × 2.000 =
    #: 512 mil transições, exatamente o que 64 × 8.000 dava, e a mesma ~1 GB de RAM.
    memory_size: int = 2_000
    warmup_steps: int = 20_000

    #: **Transições reaproveitadas por passo de ambiente.** É o parâmetro que a literatura
    #: do Dreamer chama de *train ratio*, e é o que decide se o agente aprende ou só anda.
    #:
    #: Ele é derivado, não independente: `train_steps` sai daqui, de `batch_size`, de
    #: `seq_len` e de quantos passos a coleta dá. Expor a razão em vez do número de passos
    #: é o que faz o valor continuar significando a mesma coisa quando `num_envs` muda —
    #: com `train_steps` fixo, dobrar os ambientes **metade** o aprendizado, em silêncio.
    #:
    #: O DreamerV3 do paper usa entre 32 e 1024, mas para orçamentos de ~100 mil passos.
    #: Aqui o contrato dá 5 milhões, e razão 4 já são 20 milhões de transições revisitadas.
    #:
    #: E ainda assim 4 era pouco demais, o que a execução de 5 M mediu: 39 mil passos de
    #: gradiente no total, e uma curva de avaliação **linear até o último ponto**
    #: (33,9 → 36,4 → 36,98). Uma curva que não dobra no fim do orçamento não terminou de
    #: aprender — ela ficou sem atualizações. Todos os `examples/*.yaml` da implementação
    #: de referência usam 512 ou 1024; 16 é o que cabe no relógio aqui, e quadruplica os
    #: passos de gradiente (39 mil → 156 mil). Ver `docs/DREAMERV3.md` §1.
    train_ratio: float = 16.0

    #: Deixe `None` para derivar de `train_ratio`. Fixar aqui é para ablação.
    train_steps: int = None
    collect_steps: int = 16

    #: Sonho.
    horizonte: int = 15
    gamma: float = 0.997
    lam: float = 0.95

    #: Modelo do mundo.
    kl_free: float = 1.0
    kl_dyn: float = 0.5
    kl_rep: float = 0.1
    unimix: float = 0.01

    #: 255, como no DreamerV3 de referência. Com 41 o espaçamento em `symlog` é 1 nat, e
    #: como a saída volta ao espaço real por `symexp`, errar um bin vira um fator `e`.
    n_bins: int = 255

    #: Ator e crítico.
    ent_coef: float = 3e-4
    critico_ema: float = 0.98
    critico_reg: float = 1.0
    ret_ema: float = 0.99

    lr_modelo: float = 1e-4
    lr_ator: float = 3e-5
    lr_critico: float = 3e-5

    #: Adam puro, como a referência (`models/world_model.py:124`,
    #: `models/actor_network.py:60`, `models/critic_network.py:58`). Era `adamw`, cujo
    #: padrão daqui é `weight_decay=1e-4`: decaimento de peso contínuo sobre uma recorrência
    #: ao longo de dezenas de milhares de atualizações não é neutro, e não estava declarado
    #: como desvio em lugar nenhum.
    optimizer: str = "adam"
    #: `epsilon` diferente por rede, como na referência: o modelo do mundo tem gradiente
    #: bem menor que o do ator e do crítico e precisa do denominador menor.
    eps_modelo: float = 1e-8
    eps_ator_critico: float = 1e-5

    #: Norma **global**, não por tensor, e vale para o **ator e o crítico**. `clipnorm` do
    #: Keras corta cada tensor de gradiente separadamente, e 100 por tensor não morde em
    #: rede nenhuma daqui — o limite estava inativo. A referência usa
    #: `tf.clip_by_global_norm` (`training/train_one_step.py:82,216-227`) com
    #: `actor_grad_clip = critic_grad_clip = 100.0` (`run_experiment.py:248-250`).
    max_grad_norm: float = 100.0

    #: O modelo do mundo tem limite **próprio**, e na referência ele é 10× maior:
    #: `world_model_grad_clip = 1000.0` (`run_experiment.py:246`).
    #:
    #: `None` herda `max_grad_norm`, que é o que a execução de 5 M usou — e medido no
    #: tamanho de lote do contrato a norma global do modelo do mundo fica em **384**
    #: (mín. 277, máx. 649): **100% dos passos** batem no limite de 100, cada um escalado
    #: por ~0,26. Com 1000 nenhum bateria. É o braço `clip1000` do
    #: `91_dreamerv3_ablacoes`, e o único desvio de que se tem medida direta.
    max_grad_norm_modelo: float = None

    #: `"grupo"` (o que a execução de 5 M usou) ou `"camada"` (a referência). Vale para as
    #: convoluções do encoder e do decoder; os MLPs já usam LayerNorm nos dois casos.
    norma: str = "grupo"

    #: `Dense → LayerNorm → SiLU` antes da GRU, como no repositório do Danijar, em vez do
    #: `Dense` cru. Ver `nets.dreamer.build_entrada_gru`.
    pre_gru_normalizado: bool = False

    net: str = "dreamer_small"

    def __post_init__(self):
        super().__post_init__()
        if self.preset not in PRESETS_DREAMER:
            raise ValueError(
                f"preset {self.preset!r} desconhecido. Use um de "
                f"{sorted(PRESETS_DREAMER)}")
        if self.seq_len < 4:
            raise ValueError("seq_len curto demais para uma recorrência aprender algo")
        if self.max_grad_norm_modelo is None:
            self.max_grad_norm_modelo = self.max_grad_norm
        if self.train_steps is None:
            por_iter = self.collect_steps * self.num_envs
            self.train_steps = max(
                1, round(self.train_ratio * por_iter / (self.batch_size * self.seq_len)))
        self.net = self.preset


class DreamerV3(AgentBase):
    algo = "dreamerv3"

    def __init__(self, cfg: DreamerV3Config = None, model=None, variant=None):
        cfg = cfg or DreamerV3Config()
        super().__init__(cfg, variant=variant or cfg.preset)
        keras.utils.set_random_seed(cfg.seed)

        d = PRESETS_DREAMER[cfg.preset]
        self.deter, self.grupos, self.classes = d["deter"], d["grupos"], d["classes"]
        self.dim_z = self.grupos * self.classes
        self.dim_estado = self.deter + self.dim_z
        self.bins = bins_simetricos(cfg.n_bins)

        self.encoder = build_encoder(cfg.board_size, d["canais"], norma=cfg.norma)
        self.dim_emb = self.encoder.output_shape[-1]
        self.gru = CelulaRecorrente(self.deter, name="gru")
        self.entrada_gru = build_entrada_gru(self.dim_z, d["largura"],
                                             normalizado=cfg.pre_gru_normalizado)
        self.prior = build_rssm_prior(self.deter, self.grupos, self.classes, d["largura"])
        self.post = build_rssm_post(self.deter, self.dim_emb, self.grupos, self.classes,
                                    d["largura"])
        self.decoder = build_decoder(self.dim_estado, cfg.board_size, d["canais"],
                                     norma=cfg.norma)
        self.cabecas = build_cabecas(self.dim_estado, d["largura"], cfg.n_bins)
        self.mascara = build_cabeca_mascara(self.dim_estado, d["largura"])
        self.ator = build_ator(self.dim_estado, d["largura"])
        self.critico = build_critico(self.dim_estado, d["largura"], cfg.n_bins)
        self.critico_alvo = build_critico(self.dim_estado, d["largura"], cfg.n_bins,
                                         nome="critico_alvo")
        #: A EMA começa **igual** ao crítico rápido, e não de outro sorteio. É o `init_ema()`
        #: da referência (`models/critic_network.py:84-91`). Sem ele os dois nascem de
        #: inicializações independentes e só convergem pela EMA, o que com `d = 0,98` leva
        #: ~200 atualizações — e é o alvo do regularizador nesse período.
        self.critico_alvo.set_weights(self.critico.get_weights())

        #: `self.model` é o **ator** porque é ele que `snakeai.eval` consome e é ele que o
        #: contrato mede. O resto do Dreamer é maquinaria de treino: um modelo do mundo
        #: excelente com um ator ruim vale zero na arena, e o registro tem que refletir isso.
        self.model = self.ator

        self.opt_modelo = cria_otimizador(cfg.optimizer, cfg.lr_modelo,
                                          global_clipnorm=cfg.max_grad_norm_modelo,
                                          epsilon=cfg.eps_modelo)
        self.opt_ator = cria_otimizador(cfg.optimizer, cfg.lr_ator,
                                        global_clipnorm=cfg.max_grad_norm,
                                        epsilon=cfg.eps_ator_critico)
        self.opt_critico = cria_otimizador(cfg.optimizer, cfg.lr_critico,
                                          global_clipnorm=cfg.max_grad_norm,
                                          epsilon=cfg.eps_ator_critico)

        self.env = VecSnake(cfg.num_envs, cfg.board_size,
                            rng=np.random.default_rng(cfg.seed))
        self.obs, self.mask = self.env.reset()
        self.memoria = SequenceBuffer(cfg.num_envs, cfg.memory_size,
                                      (cfg.board_size, cfg.board_size, N_CHANNELS),
                                      N_ACTIONS, seed=cfg.seed)
        self._h = tf.zeros([cfg.num_envs, self.deter])
        self._z = tf.zeros([cfg.num_envs, self.dim_z])
        self._primeiro = np.ones(cfg.num_envs, dtype=bool)
        self._ultima_acao = np.zeros(cfg.num_envs, dtype=np.int32)
        #: `tf.Variable`, e não `float`, porque o passo de treino roda em **grafo**: um
        #: atributo Python só seria atualizado na traçagem, uma vez, e depois congelaria.
        self._escala_ret = tf.Variable(1.0, trainable=False, name="escala_retorno")
        self._grad_steps = 0
        self._construido = False
        self._grafo = tf.function(self._passo_de_gradiente, reduce_retracing=True)
        self._grafo_politica = tf.function(self._passo_de_politica, reduce_retracing=True)

    # -------------------------------------------------------------- variáveis
    def _vars_modelo(self):
        partes = [self.encoder, self.entrada_gru, self.gru, self.prior, self.post,
                  self.decoder, self.cabecas, self.mascara]
        return [v for m in partes for v in m.trainable_variables]

    # ------------------------------------------------------------------- RSSM
    def _avanca(self, h, z, acao_onehot, primeiro=None):
        """Um passo determinístico do RSSM: `(h, z, a) → h'`.

        `primeiro` zera `h` e `z` onde um episódio novo começou. Sem esse reset, o modelo
        carrega o estado latente de uma cobra que já morreu para dentro da próxima
        partida — e aprende uma dinâmica que não existe.
        """
        if primeiro is not None:
            manter = 1.0 - tf.cast(primeiro, tf.float32)[:, None]
            h, z = h * manter, z * manter
            acao_onehot = acao_onehot * manter
        return self.gru(self.entrada_gru([z, acao_onehot]), h)

    def _posterior(self, h, obs, seed=None):
        emb = self.encoder(obs)
        lg = unimix(self.post([h, emb]), self.grupos, self.classes, self.cfg.unimix)
        z, lg2d = amostra_straight_through(lg, self.grupos, self.classes, seed=seed)
        return z, lg2d

    def _prior(self, h, seed=None):
        lg = unimix(self.prior(h), self.grupos, self.classes, self.cfg.unimix)
        z, lg2d = amostra_straight_through(lg, self.grupos, self.classes, seed=seed)
        return z, lg2d

    @staticmethod
    def _kl(logits_q, logits_p):
        """KL(q‖p) somada sobre os grupos, em nats. Entradas em `(..., grupos, classes)`."""
        q = tf.nn.softmax(logits_q, axis=-1)
        lq = tf.nn.log_softmax(logits_q, axis=-1)
        lp = tf.nn.log_softmax(logits_p, axis=-1)
        return tf.reduce_sum(q * (lq - lp), axis=[-1, -2])

    # ------------------------------------------------------------------ coleta
    def _passo_de_politica(self, h, z, a_ant, primeiro, obs, mask):
        """`(estado, observação) → (ação, estado novo)`. **Pura**, para caber num grafo.

        Um passo de coleta chama encoder, posterior, GRU e ator — meia dúzia de submodelos
        sobre um lote pequeno. Em eager, cada um é um despacho separado, e medido aqui isso
        é **99% do custo da coleta**: o `VecSnake` gasta 7,7 ms enquanto as chamadas de
        modelo gastam 603 ms. Não é cálculo, é overhead de chamada.

        Numa GPU isso é pior, porque cada despacho espera o Python: o treino já está em
        grafo e ficou rápido, então a coleta vira o gargalo e a placa fica ociosa
        — exatamente o que o painel de uso do Kaggle mostrava com GPU em 4%.

        A função é pura de propósito: `(h, z)` entram e saem como tensores em vez de virar
        atributo. Efeito colateral em Python dentro de `tf.function` acontece só na
        traçagem, e o estado latente congelaria no da primeira iteração.
        """
        h = self._avanca(h, z, a_ant, primeiro)
        z, _ = self._posterior(h, obs)
        logp = unimix_acoes(self.ator(tf.concat([h, z], axis=-1)), mask, self.cfg.unimix)
        return tf.random.categorical(logp, 1)[:, 0], h, z

    def _escolher(self, obs, mask):
        """Ação amostrada da política, sobre o estado latente atual. Atualiza `(h, z)`."""
        acoes, h, z = self._grafo_politica(
            self._h, self._z, tf.one_hot(self._ultima_acao, N_ACTIONS),
            tf.convert_to_tensor(self._primeiro),
            tf.convert_to_tensor(obs, tf.float32), tf.convert_to_tensor(mask))
        self._h, self._z = h, z
        self._ultima_acao = acoes.numpy().astype(np.int32)
        return self._ultima_acao

    def collect(self):
        cfg = self.cfg
        scores, vitorias = [], 0
        for _ in range(cfg.collect_steps):
            obs_ant, mask_ant, primeiro = self.obs, self.mask, self._primeiro.copy()
            acoes = self._escolher(obs_ant, mask_ant)
            self.obs, self.mask, r, d, info = self.env.step(acoes)
            self.registra_fim(info)

            # `cont` é o que a cabeça de continuação aprende. Fome é truncamento: marcar
            # 0 ali ensina que morrer de fome é o fim do mundo — e, pior, ensina isso a
            # uma cabeça que **não enxerga** o relógio de fome, porque ele não está nos 5
            # canais do contrato. O resultado seria uma taxa de risco constante espalhada
            # por todo estado. O corte da sequência continua sendo feito pelo `primeiro`
            # do passo seguinte, que zera o latente onde o episódio de fato recomeça.
            cont = 1.0 - d.astype(np.float32)
            trunc = np.zeros(cfg.num_envs, np.float32)
            if info["trunc_idx"].size:
                cont[info["trunc_idx"]] = 1.0
                # A metade que faltava. `cont` protege a cabeça de continuação; a de
                # **recompensa** continuava recebendo o `−0,5` da fome (`vec_snake.py:307`)
                # sobre um estado onde o relógio não aparece, e aprendia o único ajuste
                # possível: um risco negativo constante espalhado por todo estado. `trunc`
                # marca esses passos e `_perda_modelo` os tira do alvo. Ver §1.1 do
                # `REVISAO_ALGORITMOS.md` e `docs/DREAMERV3.md` §2.5.
                trunc[info["trunc_idx"]] = 1.0
            self.memoria.add(obs_ant, acoes, r, cont, primeiro, mask_ant, trunc)
            self._primeiro = d.copy()
            self.global_step += cfg.num_envs
            scores.extend(info["scores"].tolist())
            vitorias += info["wins"]
        self.episodes += len(scores)
        return scores, vitorias

    # --------------------------------------------------------- modelo do mundo
    def _desenrola(self, obs, act, first):
        """Desenrola o RSSM sobre uma sequência `(B, T, ...)`. Devolve estados e logits.

        O laço é em Python sobre `T` porque `T` é fixo e conhecido na configuração — o
        `tf.while_loop` só ganharia em compilação, e aqui a legibilidade da recorrência
        vale mais que os milissegundos.
        """
        B, T = tf.shape(obs)[0], obs.shape[1]
        h = tf.zeros([B, self.deter])
        z = tf.zeros([B, self.dim_z])
        a_onehot = tf.one_hot(act, N_ACTIONS)

        hs, zs, post_lg, prior_lg = [], [], [], []
        for t in range(T):
            a_ant = a_onehot[:, t - 1] if t > 0 else tf.zeros([B, N_ACTIONS])
            h = self._avanca(h, z, a_ant, first[:, t])
            lg_p = unimix(self.prior(h), self.grupos, self.classes, self.cfg.unimix)
            z, lg_q = self._posterior(h, obs[:, t])
            hs.append(h)
            zs.append(z)
            post_lg.append(lg_q)
            prior_lg.append(tf.reshape(lg_p, tf.shape(lg_q)))
        empilha = lambda xs: tf.stack(xs, axis=1)
        return empilha(hs), empilha(zs), empilha(post_lg), empilha(prior_lg)

    def _perda_modelo(self, lote):
        cfg = self.cfg
        obs = tf.convert_to_tensor(lote["obs"])
        act = tf.convert_to_tensor(lote["act"])
        first = tf.convert_to_tensor(lote["first"])

        h, z, lg_q, lg_p = self._desenrola(obs, act, first)
        estado = tf.concat([h, z], axis=-1)
        plano = tf.reshape(estado, [-1, self.dim_estado])

        recon = self.decoder(plano)
        alvo_obs = tf.reshape(obs, tf.shape(recon))
        # Bernoulli nos três canais binários, quadrático nos dois contínuos. Erro
        # quadrático em tudo era o que impedia o latente de guardar a comida — o
        # diagnóstico inteiro está em `erro_de_reconstrucao`.
        p_recon = tf.reduce_mean(erro_de_reconstrucao(recon, alvo_obs))

        # As cabeças de recompensa e continuação levam a **ação**: comer é entrar na célula
        # da comida e morrer é escolher a ação letal, e nenhuma das duas é função do estado
        # sozinho neste ambiente. Ver `build_cabecas`.
        a_1h = tf.reshape(tf.one_hot(act, N_ACTIONS), [-1, N_ACTIONS])
        r_lg, c_lg = self.cabecas([plano, a_1h])
        m_lg = self.mascara(plano)
        alvo_r = two_hot(symlog(tf.reshape(lote["rew"], [-1])), self.bins)
        # Os passos truncados por fome saem do alvo: o `−0,5` deles tem uma causa que a
        # observação não carrega (ver `collect`), e treinar a cabeça neles é pedir que ela
        # invente um risco constante. Peso, e não remoção, porque a forma do lote é fixa
        # dentro do grafo.
        peso_r = 1.0 - tf.reshape(lote["trunc"], [-1])
        p_rec = tf.reduce_sum(
            peso_r * tf.nn.softmax_cross_entropy_with_logits(alvo_r, r_lg)
        ) / tf.maximum(tf.reduce_sum(peso_r), 1.0)
        p_cont = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            tf.reshape(lote["cont"], [-1, 1]), c_lg))
        p_mask = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            tf.cast(tf.reshape(lote["mask"], [-1, N_ACTIONS]), tf.float32), m_lg))

        # KL balanceada, com free bits. Cada direção tem seu próprio `stop_gradient`:
        # é isso que faz "aprender a prever" e "não guardar lixo" serem dois termos.
        #
        # O `maximum` vem **antes** da média, elemento a elemento, como em
        # `losses/world_model_losses.py:118-146` da referência. Clipar a média fazia duas
        # coisas erradas de uma vez: enquanto a média está acima de 1 nat o clipping não
        # morde em elemento nenhum — e a execução de 5 M ficou entre 5 e 8 nats o tempo
        # todo, ou seja, os free bits estavam **desligados na prática** — e, quando a média
        # cruzasse 1, o termo sumiria de uma vez para todos, em vez de sumir onde já
        # convergiu. Bang-bang no lugar de um piso.
        kl_dyn = tf.reduce_mean(tf.maximum(
            cfg.kl_free, self._kl(tf.stop_gradient(lg_q), lg_p)))
        kl_rep = tf.reduce_mean(tf.maximum(
            cfg.kl_free, self._kl(lg_q, tf.stop_gradient(lg_p))))

        perda = (p_recon + p_rec + p_cont + p_mask
                 + cfg.kl_dyn * kl_dyn + cfg.kl_rep * kl_rep)
        partes = {"recon": p_recon, "rec": p_rec, "cont": p_cont, "mask": p_mask,
                  "kl_dyn": kl_dyn, "kl_rep": kl_rep}
        return perda, partes, tf.stop_gradient(plano)

    # ------------------------------------------------------------------- sonho
    def _sonha(self, estado0):
        """Imagina `H` passos a partir de `estado0`, usando **só** o prior.

        Nenhuma observação entra aqui. Se o modelo do mundo estiver ruim, é exatamente
        neste ponto que o treino do ator degenera — e o jeito de ver isso é comparar a
        recompensa imaginada com a real, que é o que `stats["rew_sonho"]` reporta.

        Devolve `H+1` estados mas apenas `H` recompensas e continuações: cada uma delas é
        avaliada em `(s_t, a_t)`, com a ação que o ator acabou de amostrar. É a mesma
        grandeza que o DreamerV3 de referência obtém prevendo a recompensa de chegada em
        `s_{t+1}` e consumindo `rewards[1:]`; aqui a parametrização difere porque a
        observação terminal deste ambiente é degenerada (ver `build_cabecas`).
        """
        cfg = self.cfg
        h, z = tf.split(estado0, [self.deter, self.dim_z], axis=-1)
        estados, logps, entropias, rews, conts = [], [], [], [], []

        for _ in range(cfg.horizonte):
            estado = tf.concat([h, z], axis=-1)
            mask = self.mascara(estado) > 0.0
            # um estado sem nenhuma ação viável é um artefato do modelo, não do jogo:
            # nesse caso libera todas, senão o softmax vira NaN
            mask = tf.where(tf.reduce_any(mask, axis=-1, keepdims=True), mask,
                            tf.ones_like(mask))

            # `unimix_acoes` já devolve log-probabilidades normalizadas sobre as ações
            # legais, então servem de logits para amostrar e de `log_softmax` para a
            # REINFORCE sem uma segunda normalização.
            logp_all = unimix_acoes(self.ator(estado), mask, cfg.unimix)
            a = tf.random.categorical(logp_all, 1)[:, 0]
            logps.append(tf.gather(logp_all, a[:, None], batch_dims=1)[:, 0])
            p = tf.exp(logp_all)
            entropias.append(-tf.reduce_sum(
                p * tf.where(mask, logp_all, tf.zeros_like(logp_all)), axis=-1))
            estados.append(estado)

            a_1h = tf.one_hot(a, N_ACTIONS)
            r_lg, c_lg = self.cabecas([estado, a_1h])
            rews.append(symexp(de_two_hot(r_lg, self.bins)))
            conts.append(tf.sigmoid(c_lg[:, 0]))

            h = self._avanca(h, z, a_1h)
            z, _ = self._prior(h)

        estados.append(tf.concat([h, z], axis=-1))
        empilha = lambda xs: tf.stack(xs, axis=0)
        return (empilha(estados), empilha(logps), empilha(entropias),
                empilha(rews), empilha(conts))

    def _retornos_lambda(self, rew, cont, valores):
        """`R_t = r_t + γc_t[(1-λ)V_{t+1} + λR_{t+1}]`, com `R_H = V_H`."""
        cfg = self.cfg
        R = valores[-1]
        saida = []
        for t in reversed(range(rew.shape[0])):
            R = rew[t] + cfg.gamma * cont[t] * (
                (1 - cfg.lam) * valores[t + 1] + cfg.lam * R)
            saida.append(R)
        return tf.stack(saida[::-1], axis=0)

    def _perda_ator_critico(self, estado0):
        cfg = self.cfg
        estados, logps, entropias, rew, cont = self._sonha(estado0)
        plano = tf.reshape(estados, [-1, self.dim_estado])

        # Uma passada só do crítico **rápido** sobre os `H+1` estados: ela produz o alvo do
        # retorno λ, o baseline da vantagem e os logits da perda do crítico.
        #
        # Rápido, e não a EMA. Era o `critico_alvo` que entrava aqui, e isso é DreamerV2: na
        # v3 `compute_value_targets` recebe `dream_data["values_dreamed_t0_to_H_B"]`
        # (`training/train_one_step.py:160-167`) e a vantagem recebe o mesmo tensor
        # (`losses/actor_loss.py`, `compute_scaled_value_targets`). A EMA aparece **num**
        # lugar, o regularizador da perda do crítico, lá embaixo. Com `d = 0,98` o alvo
        # atrasado custava ~50 atualizações de defasagem sobre um crítico que já estava
        # sendo treinado devagar.
        lg_v = self.critico(plano)
        v = tf.reshape(symexp(de_two_hot(lg_v, self.bins)), tf.shape(estados)[:2])
        R = self._retornos_lambda(rew, cont, tf.stop_gradient(v))

        # Peso de cada passo imaginado: o produto acumulado da continuação **prevista**.
        # Depois de uma morte imaginada o rollout continua rodando, mas aqueles estados não
        # existem — treinar ator e crítico neles é ensinar sobre um mundo que não há. O
        # `sven1977/dreamer_v3` faz o mesmo em `models/dreamer_model.py:262`:
        # `cumprod(γ·c)/γ`, que é a forma adotada aqui — o primeiro passo pesa 1 (é o estado de
        # partida, que veio do posterior e é real) e daí em diante cada um herda γ vezes a
        # probabilidade de ter sobrevivido aos anteriores. O γ desconta **entre** passos
        # imaginados na média da perda, que é grandeza diferente do γ de dentro do retorno.
        pesos = tf.stop_gradient(tf.math.cumprod(
            cfg.gamma * tf.concat([tf.ones_like(cont[:1]), cont[:-1]], axis=0),
            axis=0) / cfg.gamma)
        media = lambda x: tf.reduce_sum(pesos * x) / tf.maximum(
            tf.reduce_sum(pesos), 1e-8)

        # --- ator: REINFORCE com vantagem normalizada por percentis
        bruta = tf.maximum(_percentil(R, 95.0) - _percentil(R, 5.0), 1.0)
        self._escala_ret.assign(cfg.ret_ema * self._escala_ret
                                + (1 - cfg.ret_ema) * bruta)
        escala = tf.maximum(self._escala_ret, 1.0)
        vantagem = tf.stop_gradient((R - v[:-1]) / escala)
        p_ator = -media(logps * vantagem) - cfg.ent_coef * media(entropias)

        # --- crítico: two-hot no retorno, mais regularização para o alvo EMA
        #
        # `plano` está em ordem `t`-maior, então as primeiras `H·N` linhas são exatamente os
        # estados `t0..t_{H-1}`: dá para cortar em vez de rodar o crítico uma segunda vez.
        n_v = tf.shape(plano)[0] - tf.shape(estados)[1]
        estados_v, lg_v = plano[:n_v], lg_v[:n_v]
        pesos_v = tf.reshape(pesos, [-1])
        alvo = two_hot(symlog(tf.stop_gradient(tf.reshape(R, [-1]))), self.bins)
        alvo_ema = tf.nn.softmax(tf.stop_gradient(self.critico_alvo(estados_v)))
        ce = (tf.nn.softmax_cross_entropy_with_logits(alvo, lg_v)
              + cfg.critico_reg * tf.nn.softmax_cross_entropy_with_logits(alvo_ema, lg_v))
        p_critico = tf.reduce_sum(pesos_v * ce) / tf.maximum(tf.reduce_sum(pesos_v), 1e-8)

        info = {"rew_sonho": media(rew), "retorno": media(R), "escala_ret": escala,
                "ent_sonho": media(entropias),
                "cont_sonho": media(cont), "peso_sonho": tf.reduce_mean(pesos)}
        return p_ator, p_critico, info

    # ---------------------------------------------------------------- um passo
    def _passo_de_gradiente(self, obs, act, rew, cont, first, mask, trunc):
        """O passo inteiro em **um grafo**: desenrolar, sonhar, e aplicar os três gradientes.

        Isto é `@tf.function` por um motivo medido, não por hábito. O desenrolamento do RSSM
        é um laço Python de `seq_len` passos e o sonho é outro de `horizonte`, cada iteração
        chamando vários submodelos — em modo eager, isso vira **milhares de kernels
        minúsculos e sequenciais**. Numa GPU o custo disso é latência de lançamento, não
        cálculo: a placa fica ociosa esperando o Python. Medido nesta CPU, a perda do modelo
        caiu de 1.910 ms para 95 ms — 20×. Numa GPU a diferença é maior, porque é lá que a
        latência por kernel pesa mais.

        Consequência de projeto: nada aqui dentro pode ter efeito colateral em Python. Por
        isso `self._escala_ret` é `tf.Variable` — um `float` seria atualizado só na traçagem
        e congelaria no valor da primeira iteração, silenciosamente.
        """
        lote = {"obs": obs, "act": act, "rew": rew, "cont": cont,
                "first": first, "mask": mask, "trunc": trunc}

        with tf.GradientTape() as tape:
            perda_m, partes, estado0 = self._perda_modelo(lote)
        vars_m = self._vars_modelo()
        g_m = tape.gradient(perda_m, vars_m)
        self.opt_modelo.apply_gradients(zip(g_m, vars_m))

        with tf.GradientTape(persistent=True) as tape:
            p_ator, p_critico, info = self._perda_ator_critico(estado0)
        g_a = tape.gradient(p_ator, self.ator.trainable_variables)
        g_c = tape.gradient(p_critico, self.critico.trainable_variables)
        self.opt_ator.apply_gradients(zip(g_a, self.ator.trainable_variables))
        self.opt_critico.apply_gradients(zip(g_c, self.critico.trainable_variables))
        del tape

        d = self.cfg.critico_ema
        for a, b in zip(self.critico_alvo.weights, self.critico.weights):
            a.assign(d * a + (1 - d) * b)

        # A norma **antes** do corte, que é a única que responde se o limite está mordendo.
        # Sem ela, `max_grad_norm` é um número que ninguém consegue justificar a partir do
        # registro: o passo aplicado já saiu escalado e o log não guarda por quanto. Medido
        # por fora, o modelo do mundo fica em ~384 contra um limite de 100 — ver
        # `docs/DREAMERV3.md` §7.1.
        normas = {f"norma_{k}": tf.linalg.global_norm([g for g in gs if g is not None])
                  for k, gs in (("modelo", g_m), ("ator", g_a), ("critico", g_c))}

        return {"modelo": perda_m, "ator": p_ator, "critico": p_critico,
                **partes, **info, **normas}

    def _treina(self):
        cfg = self.cfg
        lote = self.memoria.sample(cfg.batch_size, cfg.seq_len)
        saida = self._grafo(
            tf.convert_to_tensor(lote["obs"], tf.float32),
            tf.convert_to_tensor(lote["act"], tf.int32),
            tf.convert_to_tensor(lote["rew"], tf.float32),
            tf.convert_to_tensor(lote["cont"], tf.float32),
            tf.convert_to_tensor(lote["first"], tf.bool),
            tf.convert_to_tensor(lote["mask"], tf.bool),
            tf.convert_to_tensor(lote["trunc"], tf.float32),
        )
        self._grad_steps += 1
        return {k: float(v) for k, v in saida.items()}

    def iterate(self):
        cfg = self.cfg
        scores, vitorias = self.collect()
        perdas = {}
        if self.global_step >= cfg.warmup_steps and self.memoria.pronto(cfg.seq_len):
            for _ in range(cfg.train_steps):
                perdas = self._treina()

        return {
            "train_score_mean": float(np.mean(scores)) if scores else None,
            "n_episodes": len(scores),
            "wins": vitorias,
            "memoria": len(self.memoria),
            "train_ratio": self._grad_steps * cfg.batch_size * cfg.seq_len
                           / max(1, self.global_step),
            "train_steps": cfg.train_steps,
            **perdas,
        }

    # ------------------------------------------------------------- avaliação
    def politica(self):
        return PoliticaRecorrente(self)

    def modelos_extra(self):
        """Tudo que o ator precisa para jogar — sem isto, o `.keras` não reproduz nada.

        `self.model` é o **ator**, e o ator consome `(h, z)`, que só existem depois do
        encoder, da GRU e do posterior. O crítico e o alvo entram porque `retomar()` sem
        eles recomeça o ator contra um crítico aleatório. Ver
        `docs/REVISAO_ALGORITMOS.md` §1.4.
        """
        return {
            "encoder": self.encoder, "entrada_gru": self.entrada_gru, "gru": self.gru,
            "prior": self.prior, "post": self.post, "decoder": self.decoder,
            "cabecas": self.cabecas, "mascara": self.mascara,
            "critico": self.critico, "critico_alvo": self.critico_alvo,
        }

    def aquecer(self, verbose=True):
        """A política já toca `encoder`, `post`, `gru` e `ator`; faltam os otimizadores.

        Os três nascem sem *slots* — o `cria_otimizador` não chama `build()` e o Keras só
        os cria na primeira `apply_gradients`. Construí-los aqui é o que permite ao
        `_carregar_otimizadores` restaurar o momento em vez de recusar por contagem.
        """
        super().aquecer(verbose=verbose)
        for opt, variaveis in ((self.opt_modelo, self._vars_modelo()),
                               (self.opt_ator, self.ator.trainable_variables),
                               (self.opt_critico, self.critico.trainable_variables)):
            if not (getattr(opt, "built", False) or len(opt.variables) > 2):
                opt.build(variaveis)

    def otimizadores(self):
        """Três, e o padrão do `AgentBase` só cobriria um — que aqui nem existe.

        Modelo do mundo, ator e crítico têm learning rates diferentes e estados de momento
        independentes. Retomar com o momento do modelo do mundo zerado é o pior dos três:
        ele é a peça com 95% dos parâmetros e a que leva mais tempo para sair do transiente.
        """
        return {"modelo": self.opt_modelo, "ator": self.opt_ator,
                "critico": self.opt_critico}

    @contextlib.contextmanager
    def politica_de_checkpoint(self, tag="best"):
        """Joga pelo checkpoint trocando os pesos no lugar, e devolve como estavam.

        O caminho do `AgentBase` — carregar o `.keras` e embrulhar em `keras_policy` — não
        serve aqui: a política é recorrente e mora em cinco submodelos, não num modelo só.
        A troca acontece sobre os próprios objetos, o que preserva as `tf.function` já
        traçadas; o `finally` garante que `self.model` volte a ser o do último passo, que
        é quem define a curva.
        """
        caminho, extra = self._caminho(tag, "keras"), self._caminho(tag, "npz")
        if not (os.path.exists(caminho) and os.path.exists(extra)):
            yield None
            return

        guardados = ([np.asarray(v) for v in self.ator.weights], self._pesos_extra())
        try:
            self.ator.set_weights(keras.models.load_model(caminho).get_weights())
            self.model = self.ator
            self._carregar_extra(tag)
            yield self.politica()
        finally:
            pesos_ator, pesos_extra = guardados
            for v, valor in zip(self.ator.weights, pesos_ator):
                v.assign(valor)
            for nome, m in self.modelos_extra().items():
                for i, v in enumerate(m.weights):
                    # uma camada construída preguiçosamente durante a avaliação não estava
                    # no retrato; ela nasceu depois e não há o que restaurar nela
                    valor = pesos_extra.get(f"{nome}/{i}")
                    if valor is not None:
                        v.assign(valor)
            self.model = self.ator

    def on_model_reloaded(self):
        self.ator = self.model
