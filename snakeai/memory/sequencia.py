"""Memória de **sequências contíguas** — o que o DreamerV3 consome.

Três memórias, três unidades de amostragem, e a diferença não é estilo:

* `ReplayBuffer` (DQN) sorteia **transições soltas**. Para um alvo de TD de um passo,
  `(s, a, r, s')` é tudo o que existe.
* `TrajectoryBuffer` (ACER) guarda **segmentos de rollout recentes**, porque o Retrace(λ)
  é uma recursão para trás e precisa da política que gerou aquele segmento.
* Este guarda **sequências contíguas longas de qualquer época do treino**, porque o modelo
  do mundo do Dreamer é recorrente: ele aprende `p(o_{t+1} | o_{≤t}, a_{≤t})`, e uma
  transição solta não tem `o_{≤t}`.

Como está organizado
--------------------
Um anel por ambiente, todos do mesmo tamanho, em arrays `(N, C, ...)` — `N` ambientes,
`C` de capacidade por ambiente. Amostrar é escolher `(ambiente, deslocamento)` e cortar
`T` passos.

O detalhe que decide se funciona: **a janela não pode atravessar a cabeça do anel.** Se
atravessar, a sequência mistura o passo mais recente com o mais antigo — uma
descontinuidade que o modelo aprende como se fosse física do jogo. É um erro silencioso:
nada quebra, o modelo só fica pior. `test_sampled_window_never_crosses_the_ring_head`
tranca isso.

Já cruzar um **fim de episódio** é permitido e desejado: o campo `first` marca onde
começou um episódio novo, e o RSSM zera o estado recorrente ali. É assim que o Dreamer
aprende que morrer termina o retorno.

Três campos marcam três coisas distintas, e confundi-los é o modo de falha silencioso deste
arquivo: `first` é **fronteira de episódio** (zera o latente), `cont` é **terminação** (corta
o retorno), e `trunc` é **truncamento** (o episódio continuaria; a recompensa do passo
carrega uma causa que a observação não mostra). Morrer de fome é `first` no passo seguinte,
`cont = 1` e `trunc = 1` — as três ao mesmo tempo, e nenhuma delas implica a outra.
"""

from __future__ import annotations

import numpy as np

from .replay import SumTree

__all__ = ["SequenceBuffer", "SequenciaPriorizada"]


class SequenceBuffer:
    def __init__(self, num_envs, capacidade, obs_shape, n_actions, seed=0):
        self.n = int(num_envs)
        self.c = int(capacidade)
        if self.c < 2:
            raise ValueError("capacidade por ambiente precisa de ao menos 2 passos")
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.n, self.c, *obs_shape), dtype=np.float32)
        self.act = np.zeros((self.n, self.c), dtype=np.int32)
        self.rew = np.zeros((self.n, self.c), dtype=np.float32)
        self.cont = np.zeros((self.n, self.c), dtype=np.float32)
        self.first = np.zeros((self.n, self.c), dtype=np.bool_)
        self.mask = np.ones((self.n, self.c, n_actions), dtype=np.bool_)
        #: `1` onde o passo foi **truncado** (fome), `0` no resto.
        #:
        #: `cont` e `trunc` são coisas diferentes e colapsá-las num campo só é o §2.13 do
        #: `REVISAO_ALGORITMOS.md` outra vez: `cont` diz se o episódio *continuaria*
        #: (na fome, continuaria), `trunc` diz que a recompensa daquele passo carrega uma
        #: causa que a observação não mostra. Quem consome decide o que fazer com ela — no
        #: DreamerV3, tirá-la do alvo da cabeça de recompensa.
        self.trunc = np.zeros((self.n, self.c), dtype=np.float32)

        self.cabeca = 0
        self.tamanho = 0

    # ------------------------------------------------------------------ escrita
    def add(self, obs, act, rew, cont, first, mask, trunc=None):
        i = self.cabeca
        self.obs[:, i] = obs
        self.act[:, i] = act
        self.rew[:, i] = rew
        self.cont[:, i] = cont
        self.first[:, i] = first
        self.mask[:, i] = mask
        self.trunc[:, i] = 0.0 if trunc is None else trunc
        self.cabeca = (i + 1) % self.c
        self.tamanho = min(self.tamanho + 1, self.c)

    def __len__(self):
        return self.tamanho * self.n

    def pronto(self, T):
        return self.tamanho >= T + 1

    # ---------------------------------------------------------------- amostragem
    def _inicios_validos(self, T):
        """Deslocamentos onde uma janela de `T` passos não atravessa a cabeça do anel.

        Enquanto o anel não deu a volta, os dados vão de 0 a `cabeca`, e qualquer janela
        que termine antes da cabeça vale. Depois de dar a volta, o mais antigo está *em*
        `cabeca`, e as janelas válidas começam em `cabeca` e vão até `cabeca - T`.
        """
        if self.tamanho < self.c:
            return 0, self.tamanho - T
        return self.cabeca, self.cabeca + self.c - T

    def sample(self, lote, T):
        """Devolve um dicionário de arrays `(lote, T, ...)`."""
        if not self.pronto(T):
            raise ValueError(
                f"memória tem {self.tamanho} passos por ambiente, sequência pede {T}")

        ini, fim = self._inicios_validos(T)
        envs = self.rng.integers(0, self.n, size=lote)
        desloc = self.rng.integers(ini, fim + 1, size=lote)
        idx = (desloc[:, None] + np.arange(T)[None, :]) % self.c

        linhas = envs[:, None]
        return {
            "obs": self.obs[linhas, idx],
            "act": self.act[linhas, idx],
            "rew": self.rew[linhas, idx],
            "cont": self.cont[linhas, idx],
            "first": self.first[linhas, idx],
            "mask": self.mask[linhas, idx],
            "trunc": self.trunc[linhas, idx],
        }


class SequenciaPriorizada:
    """Memória de **sequências priorizadas** — o replay do R2D2, do Agent57 e do MEME.

    Três diferenças em relação ao `SequenceBuffer` acima, e cada uma existe por uma
    exigência do algoritmo, não por gosto:

    1. **A unidade de prioridade é a sequência, não a transição.** O `PrioritizedReplayBuffer`
       do DQN prioriza `(s, a, r, s')` porque é isso que ele amostra. Aqui o alvo é um
       retorno `Q(λ)` calculado para trás sobre a janela inteira, e a janela é indivisível:
       priorizar um passo do meio dela não significa nada. O MEME (Apêndice D) usa a mistura
       de Kapturowski et al. (2018) entre o **máximo** e a **média** dos erros de TD da
       sequência, `p = η·max_t|δ_t| + (1−η)·mean_t|δ_t|`, com `η = 0,9` na Tabela 2: o
       máximo acha a surpresa isolada, a média impede que um pico solitário carregue uma
       janela de 80 passos sem graça.

    2. **As janelas se sobrepõem, com passo `periodo`.** É o `Replay Period` da Tabela 2
       (80, contra `Trace Length` 160): cada passo de ambiente entra em ~2 janelas
       diferentes, o que é o que permite ao mesmo dado ser revisitado em contextos
       distintos sem duplicá-lo na memória.

    3. **Bootstrap por política, gravado na inserção.** O campo `boot` guarda
       `γ_j·V_j(s_final)` dos passos truncados por fome, um valor por membro da família.
       É a versão da `AgentBase.bootstrap_truncados` para uma família de políticas: o
       truncamento é o mesmo para todas, mas o valor do estado final **não é** — cada `γ_j`
       desconta diferente e cada `β_j` mistura diferente. Custa `P` floats por passo (16
       contra os 500 da observação: 3%), e sem ele todo episódio encerrado por fome ensinaria
       às 16 políticas que o mundo acaba ali. Ver `docs/REVISAO_ALGORITMOS.md` §1.1.

    Sobre atravessar fronteira de episódio
    --------------------------------------
    Atravessa, e o campo `cont` corta o retorno ali. O paper diz que as sequências *"never
    cross episode boundaries"*, o que no Atari é gratuito — um episódio dura dezenas de
    milhares de passos e uma janela de 160 nunca esbarra numa fronteira. Num Snake 10×10 o
    episódio médio no começo do treino tem ~15 passos: a regra do paper deixaria a memória
    **vazia** durante o primeiro milhão de passos, que é justamente onde a eficiência de
    amostra do MEME deveria aparecer. Ver `docs/MEME.md` §2.
    """

    def __init__(self, num_envs, capacidade, obs_shape, n_actions, comprimento,
                 periodo=None, n_politicas=1, dim_extras=0, dim_estado=0, alpha=0.6,
                 beta0=0.4, eta_prioridade=0.9, eps=1e-3, seed=0):
        self.n = int(num_envs)
        self.c = int(capacidade)
        self.T = int(comprimento)
        self.periodo = int(periodo or max(1, self.T // 2))
        self.p = int(n_politicas)
        self.d_extras = int(dim_extras)
        self.d_estado = int(dim_estado)
        self.alpha = float(alpha)
        self.beta0 = float(beta0)
        self.eta = float(eta_prioridade)
        self.eps = float(eps)
        self.rng = np.random.default_rng(seed)

        if self.T < 2:
            raise ValueError("uma sequência de menos de 2 passos não tem retorno nenhum")
        #: Uma janela precisa caber na memória **e** sobrar espaço para a próxima leva antes
        #: de o anel a alcançar. Sem a folga, a janela mais velha é lida enquanto está sendo
        #: sobrescrita — o erro silencioso que o `SequenceBuffer` documenta logo acima.
        if self.c < self.T + self.periodo:
            raise ValueError(
                f"capacidade {self.c} não comporta janela de {self.T} com período "
                f"{self.periodo}: precisa de ao menos {self.T + self.periodo}")

        self.obs = np.zeros((self.n, self.c, *obs_shape), dtype=np.float32)
        self.act = np.zeros((self.n, self.c), dtype=np.int32)
        self.r_e = np.zeros((self.n, self.c), dtype=np.float32)
        self.r_i = np.zeros((self.n, self.c), dtype=np.float32)
        #: `1` enquanto o episódio continua depois deste passo, `0` na fronteira.
        self.cont = np.ones((self.n, self.c), dtype=np.float32)
        self.boot = np.zeros((self.n, self.c, self.p), dtype=np.float32)
        self.mask = np.ones((self.n, self.c, n_actions), dtype=np.bool_)
        #: Índice da política de comportamento que gerou o passo — o `j_μ` da eq. 5.
        self.pol = np.zeros((self.n, self.c), dtype=np.int32)
        #: As features não-visuais do Apêndice B.2 — ação anterior, recompensas anteriores
        #: e o *embedding* de predição de ação. Guardadas **como o ator as viu**, e não
        #: recalculadas no learner: as redes de RND e de predição de ação treinam junto, e
        #: recalcular daria uma entrada que passo nenhum do treino de fato teve. A
        #: componente episódica nem sequer é recalculável — ela depende da memória do
        #: episódio no instante em que a ação foi tomada.
        self.extras = np.zeros((self.n, self.c, self.d_extras), dtype=np.float32)
        #: `(h, c)` da LSTM **entrando** em cada passo — a *stored state strategy* do R2D2.
        #:
        #: É o que `Burn-in = 0` da Tabela 2 pressupõe. Com burn-in zero e sem estado
        #: guardado sobraria o *zero start state*, que faz o learner desenrolar a janela a
        #: partir de uma memória vazia enquanto o ator a percorreu com a memória cheia —
        #: exatamente o descasamento que Kapturowski et al. (2018) mediram e que motivou as
        #: duas técnicas. Guardar custa `2·U` floats por passo (384 contra os 500 da
        #: observação); recalcular exigiria desenrolar o episódio inteiro.
        self.estado = np.zeros((self.n, self.c, 2, self.d_estado), dtype=np.float32)

        self.cabeca = 0
        self.tamanho = 0

        #: Quantas janelas cabem por ambiente. A folga de `T` é o que garante que uma janela
        #: seja **reaproveitada** antes de os dados dela serem sobrescritos.
        self.slots_por_env = max(1, (self.c - self.T) // self.periodo)
        self.n_slots = self.n * self.slots_por_env
        self.inicio = np.zeros(self.n_slots, dtype=np.int64)
        self.valido = np.zeros(self.n_slots, dtype=bool)
        self.arvore = SumTree(self.n_slots)
        self.n_janelas = 0
        self._desde_janela = 0
        self.max_prioridade = 1.0
        #: Meia-vida de ~70 atualizações, como na PER do DQN. Ver `PrioritizedReplayBuffer`.
        self.decaimento_max = 0.99

    # ------------------------------------------------------------------ escrita
    def add(self, obs, act, r_e, r_i, cont, mask, politica, boot=None, extras=None,
            estado=None):
        """Insere um passo de **todos** os ambientes e registra janelas quando é hora.

        `extras` é `(n, d_extras)` e `estado` é `(n, 2, d_estado)` — as features não-visuais
        e o `(h, c)` que **entram** neste passo. Quem não tem recorrência passa `None`.
        """
        i = self.cabeca
        self.obs[:, i] = obs
        self.act[:, i] = act
        self.r_e[:, i] = r_e
        self.r_i[:, i] = r_i
        self.cont[:, i] = cont
        self.mask[:, i] = mask
        self.pol[:, i] = politica
        self.boot[:, i] = 0.0 if boot is None else boot
        if self.d_extras:
            self.extras[:, i] = 0.0 if extras is None else extras
        if self.d_estado:
            self.estado[:, i] = 0.0 if estado is None else estado
        self.cabeca = (i + 1) % self.c
        self.tamanho = min(self.tamanho + 1, self.c)

        self._desde_janela += 1
        if self._desde_janela >= self.periodo and self.tamanho >= self.T:
            self._desde_janela = 0
            self._registrar_janelas()

    def _registrar_janelas(self):
        """Fecha uma janela por ambiente, terminando no passo recém-escrito."""
        inicio = (self.cabeca - self.T) % self.c
        volta = self.n_janelas % self.slots_por_env
        for e in range(self.n):
            slot = e * self.slots_por_env + volta
            self.inicio[slot] = inicio
            self.valido[slot] = True
            self.arvore[slot] = self.max_prioridade ** self.alpha
        self.n_janelas += 1

    def __len__(self):
        return int(self.valido.sum())

    def pronto(self, minimo=1):
        return len(self) >= int(minimo)

    # ---------------------------------------------------------------- amostragem
    def sample(self, lote, beta=None):
        """Devolve `(dados, slots, pesos)` com arrays `(lote, T, ...)`.

        A amostragem é **estratificada** sobre a soma das prioridades — um sorteio por
        fatia, como na `PrioritizedReplayBuffer` — e os pesos de importância corrigem o
        viés que a priorização introduz, com `β` subindo até 1 ao longo do treino.
        """
        if not self.pronto(1):
            raise ValueError("memória sem nenhuma janela fechada ainda")
        beta = self.beta0 if beta is None else float(beta)
        total = self.arvore.total()
        validos = np.nonzero(self.valido)[0]

        if total <= 0:
            slots = self.rng.choice(validos, size=lote)
            pesos = np.ones(lote, dtype=np.float32)
        else:
            bordas = np.linspace(0.0, total, lote + 1)
            valores = self.rng.uniform(bordas[:-1], bordas[1:])
            slots = self.arvore.buscar(valores)
            # uma fatia pode cair num slot ainda não preenchido quando a árvore tem folhas
            # zeradas; o `searchsorted` devolve o vizinho válido mais próximo
            ruins = ~self.valido[slots]
            if ruins.any():
                slots[ruins] = self.rng.choice(validos, size=int(ruins.sum()))
            prob = np.array([self.arvore[s] for s in slots], dtype=np.float64) / total
            prob = np.maximum(prob, 1e-12)
            pesos = (len(self) * prob) ** (-beta)
            pesos = (pesos / pesos.max()).astype(np.float32)

        envs = slots // self.slots_por_env
        idx = (self.inicio[slots][:, None] + np.arange(self.T)[None, :]) % self.c
        linhas = envs[:, None]
        dados = {
            "obs": self.obs[linhas, idx],
            "act": self.act[linhas, idx],
            "r_e": self.r_e[linhas, idx],
            "r_i": self.r_i[linhas, idx],
            "cont": self.cont[linhas, idx],
            "boot": self.boot[linhas, idx],
            "mask": self.mask[linhas, idx],
            "pol": self.pol[linhas, idx],
        }
        if self.d_extras:
            dados["extras"] = self.extras[linhas, idx]
        if self.d_estado:
            # só o estado do **primeiro** passo da janela: é dali que o desenrolar parte,
            # e os seguintes o learner recalcula com os pesos de agora
            inicio = self.inicio[slots]
            dados["h0"] = self.estado[envs, inicio, 0]
            dados["c0"] = self.estado[envs, inicio, 1]
        return dados, slots, pesos

    # -------------------------------------------------------------- prioridades
    @staticmethod
    def prioridade_da_sequencia(deltas, eta=0.9):
        """`η·max_t|δ_t| + (1−η)·mean_t|δ_t|` sobre `(lote, T)` — Kapturowski et al. (2018).

        Os dois termos discordam de propósito. O máximo é sensível ao passo em que algo
        inesperado aconteceu, que é a razão de existir da priorização; a média impede que
        uma janela de 80 passos entre no topo da fila por causa de um único deles. `η = 0,9`
        é a `Max Priority Weight` da Tabela 2 do MEME.
        """
        d = np.abs(np.asarray(deltas, dtype=np.float64))
        return float(eta) * d.max(axis=-1) + (1.0 - float(eta)) * d.mean(axis=-1)

    def update_priorities(self, slots, prioridades):
        p = np.abs(np.asarray(prioridades, dtype=np.float64)) + self.eps
        for s, pi in zip(np.asarray(slots).ravel(), p.ravel()):
            self.arvore[int(s)] = pi ** self.alpha
        self.max_prioridade = max(float(p.max()),
                                  self.max_prioridade * self.decaimento_max)
