"""MEME — *MEME is an Efficient Memory-based Exploration agent* (Kapturowski et al., 2022).

O paper se chama *Human-level Atari 200x faster*, e o "200x" é o assunto: o Agent57 foi o
primeiro agente a passar do humano nos 57 jogos do ALE, e cobrou 78 bilhões de quadros por
isso. O MEME faz o mesmo em 390 milhões. Não é um algoritmo novo — é o Agent57 com sete
consertos, cada um endereçando um gargalo **nomeado**, e o paper os rotula por tipo de
limitação. Este módulo implementa os sete.

Os sete consertos
-----------------
``A1`` **Bootstrap pela rede online, com região de confiança.** A rede-alvo estabiliza e
   custa velocidade: nada aprendido pode propagar mais rápido do que ela é copiada. O MEME
   faz bootstrap pela rede **online** e recupera a estabilidade filtrando quais passos
   entram na perda. Mascara-se um passo quando as **duas** condições valem: o valor online
   saiu da região de confiança de `α·σ_j` em torno do alvo (eq. 1) **e** o erro de TD
   aponta para fora dela (eq. 2). Um valor longe do alvo mas voltando não é instabilidade —
   é aprendizado, e mascará-lo seria desligar justamente o que se queria acelerar. Na
   ablação da Figura 4 é o conserto que mais pesa. Ver `regiao_de_confianca`.

``A2`` **Soft Watkins Q(λ).** O Retrace corta traços agressivamente quando a política de
   comportamento é `ε`-gulosa, e a informação para de subir pela sequência; o Q(λ) do Peng
   não corta nada e degrada quando o dado fica off-policy. O MEME propõe o meio-termo: o
   corte do Watkins com uma **tolerância** `κ` — a ação tomada conta como gulosa se estiver
   a menos de `κ|Q|` da melhor —, e a esperança sob `π` no lugar do `max`. Com `κ = 0` e
   `π` gulosa recupera-se o Watkins Q(λ) exato. Ver `coeficientes_soft_watkins` e
   `soft_watkins`.

``B1`` **Normalização da perda e da prioridade.** A família tem 16 políticas com `γ` de
   0,97 a 0,9997 e pesos de recompensa intrínseca de 0 a 0,1: os `Q` variam em escala por
   ordens de grandeza, e sem normalizar os maiores dominam o gradiente. Divide-se o erro de
   TD por `σ_j = max(σ_j^corrente, σ_j^lote, 0,01)`. Ver `NormalizadorTD`.

``B2`` **Treino de mistura cruzada.** O Agent57 treinava só a política que coletou a
   trajetória. Aqui treinam-se todas, com peso `η` na de comportamento e `(1−η)/N` no
   resto (eq. 5). O que torna isso barato é a arquitetura: as cabeças emitem `N` conjuntos
   de `Q` numa passada, em vez do *one-hot* na LSTM da UVFA original.

``C1`` **Tronco sem normalização.** Camadas de normalização atrapalharam no cenário deles;
   entra uma variante da NFNet, com profundidade estocástica de máscara **fixa ao longo da
   trajetória** — reamostrá-la a cada passo injetaria ruído nos valores de bootstrap. Ver
   `snakeai/nets/nfnet.py`.

``C2`` **Tronco compartilhado, perda combinada.** `Q_e` e `Q_i` deixam de ser duas redes
   independentes e passam a ser duas cabeças sobre o mesmo tronco, treinadas pela perda
   sobre `Q = Q_e + β_j·Q_i` — a eq. 6 mostra que a perda decomposta perde os termos
   cruzados, e é o `Q` total que induz o comportamento.

``D`` **Destilação de política.** A ação gulosa de um agente de valor troca com frequência
   entre atualizações consecutivas (*policy churn*), e isso envenena as correções
   off-policy: os traços cortam mais e o bootstrap fica mais ruidoso. Treina-se uma cabeça
   `π_dist` explícita para imitar a política `ε`-gulosa induzida por `Q` (eq. 8), com a
   perda mascarada onde uma restrição de KL é violada. É `π_dist` quem age, e é
   `π'_dist = softmax(log π_dist / τ)` a política sob a qual o Soft Watkins toma esperança.

Mais o que o MEME herda do Agent57 e sem o que nada disso significa nada: a **família de N
políticas** indexadas por `(β_j, γ_j)` (eqs. 9 e 10), o **meta-controlador bandit** que
escolhe qual delas age em cada episódio (`BanditUCBDescontado`), e a **recompensa
intrínseca NGU** — novidade episódica por k-vizinhos sobre um embedding controlável,
modulada por uma novidade de longo prazo vinda de RND (eqs. 11 a 14).

Desvios declarados em relação ao paper
--------------------------------------
Cinco. Todos com o motivo escrito em `docs/MEME.md`; os três primeiros são o contrato deste
repositório, os dois últimos são o tabuleiro.

* **Processo único.** O paper roda 64 atores, 5 avaliadores, um bandit e um learner em
  máquinas separadas, com um servidor de inferência no meio. Aqui os atores são o
  `VecSnake` vetorizado e o learner é o mesmo laço; a razão amostras-por-inserção
  (`Replay Ratio` 6,0 da Tabela 2) é preservada derivando quantas atualizações cabem em
  cada bloco de coleta.
* **Sem núcleo recorrente e sem as features não-visuais do Apêndice B.2/B.3.** O
  `self.model` deste repositório precisa ser um modelo de **entrada única** `obs → saídas`:
  é o que o exportador para TFLite, a conferência de paridade de ação e a régua de
  avaliação assumem, e é o que torna a pasta da execução autossuficiente. A observação do
  contrato é markoviana a menos do relógio da fome, que é escondido de **todos** os
  algoritmos igualmente (ver `docs/CANAL_DE_FOME.md`). A recorrência é herdada do R2D2 e
  não é um dos consertos ablacionados na Figura 4. As **sequências** continuam: o estimador
  de retorno precisa delas.
* **Tronco do contrato por padrão.** `net="resnet_small"` mantém a linha do MEME comparável
  com as outras doze na arena; `net="nfnet_small"` liga o `C1` inteiro e ganha identidade
  própria na arena pelo nome da variante. O que é **do MEME** — bloco pré-cabeças, cabeças
  — nunca normaliza, em qualquer um dos dois.
* **Janela de 80 passos com período 40**, no lugar dos 160/80 da Tabela 2, e ela **pode**
  atravessar fronteira de episódio, com o `cont` cortando o retorno ali. Ver
  `SequenciaPriorizada`.
* **Bandit com janela de desconto sobre o score do episódio.** O retorno extrínseco não
  descontado do Snake é o score, que é o que a arena mede.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from ..bandit import BanditUCBDescontado
from ..env.vec_snake import N_ACTIONS, VecSnake
from ..eval import MASK_NEG
from ..memory.sequencia import SequenciaPriorizada
from ..nets.meme import (build_meme, build_predicao_de_acao, build_rnd,
                        dim_extras)
from ..otimizadores import cria_otimizador
from .base import AgentBase, BaseConfig

__all__ = ["MEMEConfig", "MEME", "PoliticaMEME", "familia_beta_gamma", "h_escala",
           "h_inversa", "coeficientes_soft_watkins", "soft_watkins",
           "regiao_de_confianca", "NormalizadorTD", "MemoriaEpisodica", "monta_extras",
           "comprime"]


# ------------------------------------------------------- a família de políticas
def familia_beta_gamma(n_politicas, beta_im=0.1, gamma_max=0.9997, gamma_min=0.97):
    """`(betas, gammas)` das `N` políticas — eqs. 9 e 10 do Apêndice E.

    ``β_i = 0`` se `i = 0`, ``β_IM`` se `i = N−1`, e ``β_IM·σ(8·(2i−(N−2))/(N−2))`` no meio:
    uma sigmoide que passa de zero a `β_IM` no miolo da família. O índice **0 é a política
    puramente extrínseca** — a única treinada só na recompensa do jogo — e é ela que a
    arena mede.

    ``γ_i = 1 − exp( (N−1−i)/(N−1)·log(1−γ_max) + i/(N−1)·log(1−γ_min) )``: interpolação
    geométrica em `1−γ`, não em `γ`. É a diferença entre uma família que espalha horizontes
    (de ~3.300 passos a ~33) e uma que amontoa tudo perto de `γ_max`.

    A eq. 10 **como impressa** traz `log(1−γ_max)` nos dois termos, o que a tornaria
    constante e igual a `γ_max`. A Figura 6 do próprio paper mostra `γ` caindo de 0,9997 a
    0,97 ao longo dos 16 índices, e o texto logo abaixo diz que os dois parâmetros são o
    máximo e o **mínimo** — é uma errata, e é assim que o Agent57 (Badia et al., 2020) a
    escreve. Ver `docs/MEME.md` §1.
    """
    n = int(n_politicas)
    if n < 1:
        raise ValueError("a família precisa de ao menos uma política")
    i = np.arange(n, dtype=np.float64)
    if n == 1:
        return np.zeros(1), np.array([gamma_max])

    betas = np.empty(n, dtype=np.float64)
    betas[0] = 0.0
    betas[n - 1] = beta_im
    if n > 2:
        meio = i[1:n - 1]
        x = 8.0 * (2.0 * meio - (n - 2.0)) / (n - 2.0)
        betas[1:n - 1] = beta_im / (1.0 + np.exp(-x))

    peso = i / (n - 1.0)
    gammas = 1.0 - np.exp((1.0 - peso) * np.log(1.0 - gamma_max)
                          + peso * np.log(1.0 - gamma_min))
    return betas.astype(np.float64), gammas.astype(np.float64)


# --------------------------------------------------------- reescala de valores
#: O `0,001·x` da Tabela 2 — sem ele `h` não é invertível de forma estável longe da origem.
EPS_RESCALA = 1e-3


def h_escala(x, eps=EPS_RESCALA):
    """`h(x) = sgn(x)(√(|x|+1) − 1) + εx` — a reescala de valor da Tabela 2.

    Comprime a faixa de `Q` sem cortar informação: um retorno de 97 vira ~9,8, e a mesma
    função serve para todas as 16 políticas, cujos retornos diferem em ordens de grandeza
    porque `γ` e `β` diferem. É a reescala do R2D2/Agent57, e a razão de o erro de TD ser
    medido **no espaço transformado** — que é onde a normalização `B1` também opera.
    """
    return tf.sign(x) * (tf.sqrt(tf.abs(x) + 1.0) - 1.0) + eps * x


def h_inversa(x, eps=EPS_RESCALA):
    """A inversa exata de `h_escala`."""
    raiz = tf.sqrt(1.0 + 4.0 * eps * (tf.abs(x) + 1.0 + eps))
    return tf.sign(x) * (tf.square((raiz - 1.0) / (2.0 * eps)) - 1.0)


# ------------------------------------------------------ A2 · Soft Watkins Q(λ)
def coeficientes_soft_watkins(q, acoes, pi, lam, kappa):
    """`λ_t` da eq. 4 — a esperança sob `π` do indicador de "quase gulosa".

    ``λ_t = λ · E_{a∼π(·|x_t)}[ 1{ Q(x_t, a_t) ≥ Q(x_t, a) − κ|Q(x_t, a)| } ]``

    Lido devagar: para cada ação `a` que `π` considera, pergunta-se se a ação **tomada**
    `a_t` vale ao menos tanto quanto ela, com uma tolerância proporcional à escala de
    `Q(x_t,a)`. O traço é a fração de `π` que a ação tomada domina.

    * `κ = 0` e `π` gulosa devolvem `λ·1{a_t ∈ argmax}` — o Watkins Q(λ) exato, que corta o
      traço inteiro no primeiro passo não-guloso;
    * `κ` grande devolve `λ` sempre — o Q(λ) do Peng, sem correção nenhuma.

    A tolerância ser **relativa** a `|Q|` e não absoluta é o que faz o mesmo `κ = 0,01`
    valer para as 16 políticas ao mesmo tempo. A Figura 5 do paper mede exatamente esta
    quantidade: `λ` médio de 0,25 no Retrace contra ~0,8 aqui.

    Formas: `q` é `(..., A)`, `acoes` é `(...)` inteiro, `pi` é `(..., A)`.
    """
    q_tomada = tf.gather(q, acoes[..., None], batch_dims=len(q.shape) - 1)
    dentro = tf.cast(q_tomada >= q - kappa * tf.abs(q), q.dtype)
    return lam * tf.reduce_sum(pi * dentro, axis=-1)


def soft_watkins(rec, valores, cont, lambdas, gamma):
    """O retorno da eq. 3 com `max → E_π`, pela recursão para trás.

    ``G_t = V_t + δ_t + γ·cont_t·λ_{t+1}·(G_{t+1} − V_{t+1})``, com
    ``δ_t = r_t + γ·cont_t·V_{t+1} − V_t`` e ``V_t = E_{a∼π}[Q(x_t,a)]``.

    O traço que multiplica o resíduo do passo `t+1` é o `λ` **daquele** passo, não o de `t`:
    a correção off-policy se aplica ao futuro que se está importando, e é a convenção do
    Retrace da qual o Soft Watkins deriva. O último passo da janela não tem futuro dentro
    dela e entra com `G = V`, que é o bootstrap da janela.

    Formas: tudo `(B, T, P)`; `gamma` é `(P,)` — e precisa ser `(P,)`, não
    `(1, 1, P)`: dentro da recursão os fatores são `(B, P)`, e um eixo unitário à
    esquerda os difundiria para `(1, B, P)`. Devolve `(B, T, P)`.
    """
    T = rec.shape[1]
    v_prox = tf.concat([valores[:, 1:], valores[:, -1:]], axis=1)
    delta = rec + gamma * cont * v_prox - valores

    g = valores[:, T - 1]
    saida = [g]
    for t in range(T - 2, -1, -1):
        g = (valores[:, t] + delta[:, t]
             + gamma * cont[:, t] * lambdas[:, t + 1] * (g - valores[:, t + 1]))
        saida.append(g)
    return tf.stack(saida[::-1], axis=1)


# ------------------------------------------------------- A1 · região de confiança
def regiao_de_confianca(q_online, q_alvo, retorno, sigma, alpha):
    """Máscara `1 = o passo entra na perda` — eqs. 1 e 2, negadas.

    Mascara-se quando as **duas** valem:

    1. ``|Q(θ) − Q(θ_T)| > α·σ_j`` — o valor online saiu da região em torno do alvo;
    2. ``sgn(Q(θ) − Q(θ_T)) ≠ sgn(Q(θ) − G)`` — e o erro de TD aponta para **fora** dela.

    A segunda é o que separa isto de um simples corte por distância. Um valor que já saiu da
    região mas cujo alvo o traz de volta está convergindo; travá-lo seria desligar a
    propagação que o bootstrap online existe para acelerar. O `α` é o `β_std = 2,0` da
    Tabela 2 — a região tem dois desvios-padrão de erro de TD de largura, e por isso ela
    **acompanha a escala** de cada `Q_j`, que é o que a versão de limiar constante do PPO
    não faz.
    """
    fora = tf.abs(q_online - q_alvo) > alpha * sigma
    aponta_fora = tf.sign(q_online - q_alvo) != tf.sign(q_online - retorno)
    return 1.0 - tf.cast(tf.logical_and(fora, aponta_fora), q_online.dtype)


# --------------------------------------------------------- B1 · normalização
class NormalizadorTD:
    """`σ_j = max(σ_j^corrente, σ_j^lote, ε)` — o denominador do erro de TD (`B1`).

    Duas estimativas, e a que manda é a maior. A **corrente** é uma média móvel do desvio
    padrão dos erros de TD daquela política e é a memória do regime; a do **lote** é a
    medida agora e é o que impede a normalização de amplificar um lote que por acaso está
    quieto. O piso `ε = 0,01` é o que impede a amplificação de ruído quando as duas
    encolhem — o paper fixa esse valor em todos os experimentos.

    As estatísticas ficam **no learner**, e não nos atores: é o desvio declarado do paper em
    relação a Schaul et al. (2021), e é o que permite corrigir a distribuição de amostragem
    com os pesos de importância da priorização.
    """

    def __init__(self, n_politicas, eps=0.01, decaimento=0.99):
        self.n = int(n_politicas)
        self.eps = float(eps)
        self.decaimento = float(decaimento)
        #: Começa em **zero**, e não no piso: a correção de viés abaixo é a do Adam e
        #: pressupõe origem zero. Iniciar no piso e corrigir depois divide o primeiro lote
        #: por `eps/(1−decaimento)` — 100× o piso, com o sinal contrário ao pretendido.
        self.corrente = np.zeros(self.n, dtype=np.float64)
        self.passos = 0

    def atualizar(self, deltas):
        """`deltas` é `(B, T, P)`. Devolve `σ` `(P,)`, já com o piso aplicado."""
        d = np.asarray(deltas, dtype=np.float64)
        lote = d.reshape(-1, self.n).std(axis=0)
        self.passos += 1
        # correção de viés do arranque, como no Adam: sem ela os primeiros lotes são
        # divididos por um `σ` puxado para o valor inicial e a perda nasce inflada
        self.corrente = (self.decaimento * self.corrente
                         + (1.0 - self.decaimento) * lote)
        corr = self.corrente / (1.0 - self.decaimento ** self.passos)
        return np.maximum(np.maximum(corr, lote), self.eps)

    def corrigida(self):
        """Só a estimativa **corrente**, sem o `max` com o lote — é a metade que mora aqui.

        O `σ_j^lote` do paper é o desvio padrão do lote que está sendo treinado, e ele só
        existe **dentro** do grafo, depois de os erros de TD daquele lote serem calculados.
        Então o `max(σ^corrente, σ^lote, ε)` acontece lá, e este método é o que atravessa
        a fronteira.
        """
        if self.passos == 0:
            return np.full(self.n, self.eps)
        return self.corrente / (1.0 - self.decaimento ** self.passos)

    def estado(self):
        return {"corrente": self.corrente.tolist(), "passos": self.passos}

    def carregar(self, estado):
        if not estado:
            return
        self.corrente = np.asarray(estado["corrente"], dtype=np.float64)
        self.passos = int(estado["passos"])


# ------------------------------------------------------------- NGU · episódica
class MemoriaEpisodica:
    """A recompensa intrínseca **episódica** do NGU — Algoritmo 1 do Apêndice G.2.

    A ideia em uma frase: dentro de um episódio, um estado vale a pena na medida em que se
    parece pouco com os que já foram visitados **neste** episódio. A conta é uma
    pseudocontagem por núcleo sobre os `k` vizinhos mais próximos:

    ``r^ep_t = 1 / (√(Σ_i K(f(x_t), N_k[i])) + c)``,   ``K(x,y) = ε / (d²(x,y)/d̄² + ε)``

    com `d̄²` a média corrente do quadrado da distância aos `k` vizinhos — é ela que torna a
    escala do embedding irrelevante — e um **agrupamento** `d_n ← max(d_n − ξ, 0)` que zera
    distâncias pequenas demais para significar alguma coisa. Acima de uma similaridade
    máxima `s_m` a recompensa é zerada: um estado idêntico a muitos outros não é novidade
    nenhuma, e sem esse corte `1/s` continuaria pagando um pouco por ele.

    A memória **começa vazia a cada episódio**. É o que distingue esta novidade da de longo
    prazo do RND: aqui um estado revisitado três episódios depois volta a ser novo, e é isso
    que produz a exploração dirigida dentro do episódio.

    As constantes `k`, `c`, `ε`, `ξ` e `s_m` não estão na Tabela 2 do MEME — ele herda o
    componente inteiro do NGU (Badia et al., 2019), e são os valores de lá.
    """

    def __init__(self, num_envs, dim, capacidade=512, k=10, c=1e-3, eps=1e-3, xi=8e-3,
                 sim_max=8.0, minimo=None):
        self.n = int(num_envs)
        self.cap = int(capacidade)
        self.k = int(k)
        self.c = float(c)
        self.eps = float(eps)
        self.xi = float(xi)
        self.sim_max = float(sim_max)
        #: Quantos vizinhos a memória precisa ter antes de pagar qualquer coisa. O
        #: Algoritmo 1 não tem esse piso, e no Atari ele não faria falta: os `k` primeiros
        #: passos de um episódio de ~27 mil são ruído. Num Snake 10×10 o episódio médio no
        #: começo do treino tem ~15 passos, e sem o piso **quase todo passo do treino**
        #: seria pago com uma pseudocontagem somada sobre menos de `k` termos — inflada por
        #: construção, e justamente onde `c`, `ε` e `s_m` deixam de significar o que
        #: significam. Ver `docs/MEME.md` §6.
        self.minimo = int(k if minimo is None else minimo)
        #: Contagem de passos vistos, para a média de `d̄²` ser incremental (rápida no
        #: começo, estável depois) em vez de uma EMA de constante de tempo fixa.
        self.contagem = np.zeros(self.n, dtype=np.int64)
        self.emb = np.zeros((self.n, self.cap, int(dim)), dtype=np.float32)
        self.tam = np.zeros(self.n, dtype=np.int64)
        self.pos = np.zeros(self.n, dtype=np.int64)
        #: Média corrente de `d²` aos `k` vizinhos, por ambiente. Começa em 1 para o
        #: primeiro passo do episódio não dividir por zero.
        self.d2_media = np.ones(self.n, dtype=np.float64)

    def reiniciar(self, idx):
        """Esvazia a memória dos ambientes em `idx` — chamado no fim de cada episódio."""
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size:
            self.tam[idx] = 0
            self.pos[idx] = 0
        # `d2_media` **não** é zerada: ela é a régua da escala do embedding, e o Algoritmo 1
        # a descreve como uma média corrente das distâncias, não como estado do episódio.
        # Zerá-la faria os primeiros passos de cada episódio serem medidos contra uma escala
        # arbitrária — e é essa a diferença entre uma recompensa episódica de ~10 e uma de
        # ~140 no passo 2.

    def recompensa(self, embed):
        """`(n,)` de recompensa episódica para os embeddings `(n, dim)`, e os arquiva.

        Vetorizado sobre os ambientes: a distância a **toda** a memória é uma subtração em
        lote, e as posições ainda não preenchidas entram com `+inf` para não competirem no
        `argpartition`. Um laço Python por ambiente aqui custaria mais que a rede.
        """
        x = np.asarray(embed, dtype=np.float32)
        d2 = ((self.emb - x[:, None, :]) ** 2).sum(axis=-1)
        validos = np.arange(self.cap)[None, :] < self.tam[:, None]
        d2 = np.where(validos, d2, np.inf)

        k = min(self.k, self.cap)
        parcial = np.partition(d2, k - 1, axis=1)[:, :k]
        vazio = ~np.isfinite(parcial)
        parcial = np.where(vazio, 0.0, parcial)
        n_viz = np.maximum((~vazio).sum(axis=1), 1)

        media_lote = parcial.sum(axis=1) / n_viz
        tem = self.tam >= self.minimo
        vistos = self.tam > 0
        self.contagem += vistos
        taxa = 1.0 / np.maximum(np.minimum(self.contagem, 10_000), 1)
        self.d2_media = np.where(vistos,
                                 self.d2_media + taxa * (media_lote - self.d2_media),
                                 self.d2_media)

        dn = parcial / np.maximum(self.d2_media, 1e-8)[:, None]
        dn = np.maximum(dn - self.xi, 0.0)
        kv = np.where(vazio, 0.0, self.eps / (dn + self.eps))
        s = np.sqrt(kv.sum(axis=1)) + self.c
        r = np.where((s > self.sim_max) | ~tem, 0.0, 1.0 / s)

        # arquiva depois de medir: um estado não pode ser vizinho de si mesmo
        linhas = np.arange(self.n)
        self.emb[linhas, self.pos] = x
        self.pos = (self.pos + 1) % self.cap
        self.tam = np.minimum(self.tam + 1, self.cap)
        return r.astype(np.float32)



# --------------------------------------------------- features não-visuais (B.2)
def comprime(x):
    """A mesma `h` da Tabela 2, em NumPy — para as **features**, não para os valores.

    O Apêndice B.2 alimenta a rede com as recompensas do passo anterior. No Atari elas
    entram cortadas em ±1; aqui não. A extrínseca vai de −1 a +2, mas a episódica do NGU
    fica em ~10 no regime normal e passa de 150 num estado genuinamente novo — e um canal
    de entrada com essa faixa domina a primeira camada da projeção de `extras` por
    construção, antes de qualquer aprendizado.

    Comprimir com a **mesma** função que o paper já usa para os valores é o conserto de
    menor invenção possível: 150 vira 11,3, 10 vira 2,3, o sinal e a ordem se preservam, e
    não entra hiperparâmetro novo. Ver `docs/MEME.md` §6.
    """
    x = np.asarray(x, dtype=np.float32)
    return (np.sign(x) * (np.sqrt(np.abs(x) + 1.0) - 1.0)
            + EPS_RESCALA * x).astype(np.float32)


def monta_extras(acao, r_e, r_ngu, r_rnd, r_ep, embed, n_actions=N_ACTIONS):
    """O vetor de features não-visuais do Apêndice B.2, na ordem de `FATIAS_EXTRAS`.

    Tudo aqui é do passo **anterior** — é isso que "previous action / previous reward"
    quer dizer. As três recompensas passam por `comprime`; a ação vira one-hot (com três
    ações, a `Dense(32)` do encoder sobre o one-hot é a tabela de lookup 3×32 que o paper
    chama de *embedding*); o *embedding* de predição de ação entra cru, que é a escala em
    que a rede que o produz o treina.
    """
    acao = np.asarray(acao, dtype=np.int64)
    n = acao.shape[0]
    embed = np.asarray(embed, dtype=np.float32)
    saida = np.zeros((n, int(n_actions) + 4 + embed.shape[1]), dtype=np.float32)
    saida[np.arange(n), acao] = 1.0
    saida[:, n_actions + 0] = comprime(r_e)
    saida[:, n_actions + 1] = comprime(r_ngu)
    saida[:, n_actions + 2] = comprime(r_rnd)
    saida[:, n_actions + 3] = comprime(r_ep)
    saida[:, n_actions + 4:] = embed
    return saida


@dataclass
class MEMEConfig(BaseConfig):
    """Os padrões são os da Tabela 2 do paper, salvo os desvios listados em `docs/MEME.md`."""

    #: O tronco do `C1`, sem camadas de normalização. É o padrão **do MEME**, e não do
    #: repositório: a variante da execução leva o nome do tronco, então `meme/nfnet_small`
    #: e `meme/resnet_small` nunca se misturam na arena. O precedente é o DreamerV3, cujo
    #: braço principal também roda o tronco dele (`dreamer_small`) e não o do contrato.
    net: str = "nfnet_small"
    num_envs: int = 64

    # ------------------------------------------------- a família (Apêndice E)
    #: `Num Mixtures`. As 16 políticas `(β_j, γ_j)` das eqs. 9 e 10.
    n_politicas: int = 16
    #: `IM Reward Scale β_IM`.
    beta_im: float = 0.1
    #: `Max Discount` / `Min Discount`.
    gamma_max: float = 0.9997
    gamma_min: float = 0.97
    #: Qual membro a arena mede. **0 é o único puramente extrínseco** (`β_0 = 0`) — o paper
    #: manda o avaliador perguntar ao bandit qual é o braço guloso, o que não se recupera de
    #: um `.keras` sozinho, e o número da arena precisa ser reproduzível pelo arquivo. Ver
    #: `docs/MEME.md` §4.
    indice_alvo: int = 0

    # ------------------------------------------------------- A1 · confiança
    #: `β_std` da Tabela 2 — a largura da região, em desvios-padrão de erro de TD.
    alpha_confianca: float = 2.0
    #: `False` faz o bootstrap pela rede-alvo: é a ablação que a Figura 4 aponta como a mais
    #: cara de todas.
    bootstrap_online: bool = True
    #: A rede-alvo existe mesmo com bootstrap online — é ela o centro da região de
    #: confiança. O período não está na Tabela 2, e copiar o 400 do R2D2 seria copiar o
    #: número errado: lá ele são 0,1% dos passos do learner, e aqui o orçamento do contrato
    #: compra ~2.930 atualizações no total, então 400 seriam **14%** do treino inteiro. O
    #: que importa é a fração, não a contagem: 100 dá ~3% e ~29 sincronizações.
    #:
    #: E a direção do erro é conhecida nos dois extremos. Alvo velho demais: `|Q(θ) − Q(θ_T)|`
    #: cresce sozinho, a região de confiança mascara cada vez mais, e o `A1` passa a frear o
    #: que existe para acelerar. Alvo novo demais: a diferença some, nada é mascarado, e o
    #: `A1` deixa de estabilizar. `confianca_frac` no registro é o instrumento — se ela ficar
    #: em 1,00 o treino inteiro, a região nunca agiu.
    alvo_periodo: int = 100

    # -------------------------------------------------- A2 · Soft Watkins Q(λ)
    lam: float = 0.95
    #: `Soft Watkins-Q(λ) Threshold κ`. Zero recupera o Watkins Q(λ) exato.
    kappa: float = 0.01

    # ------------------------------------------------------ B1 · normalização
    #: O piso de `σ`, fixado em 0,01 em todos os experimentos do paper.
    sigma_eps: float = 0.01
    sigma_decaimento: float = 0.99
    #: `False` desliga a normalização — a ablação `B1` da Figura 4.
    normalizar_td: bool = True

    # ---------------------------------------------------- B2 · mistura cruzada
    #: `Cross-Mixture η`. `1,0` treina só a política de comportamento (o Agent57).
    eta_mistura: float = 0.5

    # ------------------------------------------------------------ C1 · a rede
    #: `Residual Drop Rate` — a profundidade estocástica, que mora no tronco `nfnet_*`.
    taxa_drop: float = 0.25
    #: O paper usa 1024 nas cabeças **e** na LSTM. 192 é a redução para um tabuleiro 10×10:
    #: com 1024 a rede sozinha passaria de 20 M de parâmetros num benchmark cujo maior
    #: modelo tem 3,7 M. A razão entre as duas é preservada — o paper as mantém iguais.
    largura: int = 192
    unidades_lstm: int = 192

    # -------------------------------------------------------- D · destilação
    #: `π'_dist Softmax Temperature τ`. O paper testou `[0, 1]`: perto de 1 estabiliza,
    #: perto de 0 aprende mais rápido, e 0,25 é o meio-termo que eles escolheram.
    tau_dist: float = 0.25
    #: O `ε` da política gulosa que serve de alvo da destilação — *"a simple regularizer to
    #: prevent the policy logits from growing too large"*.
    epsilon_dist: float = 1e-4
    #: `Max KL C_KL`: acima disso a perda de destilação é mascarada naquele passo.
    kl_max: float = 0.5
    #: O `ε` com que o agente **age**, sobre `G_ε(π_dist)`. O paper não o distingue do de
    #: cima; um valor tão baixo torna o comportamento quase determinístico, e quem explora
    #: passa a ser inteiramente `β_j·r_i` e a família. Ver `docs/MEME.md` §5.
    epsilon_acao: float = 1e-4
    #: Peso da perda de destilação na perda total. Não está na Tabela 2 — o paper as soma.
    coef_destilacao: float = 1.0

    # ------------------------------------------------------------- replay
    #: `Trace Length` e `Replay Period` da Tabela 2. O laço sobre `T` é só a `LSTMCell`: o
    #: tronco e as cabeças rodam em lote único sobre `(B·T)`, então dobrar `T` e metade
    #: `train_steps` custa o mesmo — que é o que permite manter os 160 do paper.
    trace_length: int = 160
    replay_period: int = 80
    #: `Batch Size`, em **sequências**.
    batch_size: int = 64
    #: Capacidade da memória, **por ambiente**, em passos. O paper guarda `2×10⁵`
    #: trajetórias; aqui o limite é a RAM da sessão gratuita — com 2.000 e 64 ambientes são
    #: 128 mil passos e ~520 MB entre observação e estado recorrente.
    memory_size: int = 2_000
    #: `Replay Ratio` da Tabela 2, que o paper chama pelo nome completo: **samples per
    #: insert**. A unidade dos dois lados é a **sequência**, e não a transição:
    #:
    #: * *insert* — `SequenciaPriorizada.add` registra **uma** janela por ambiente a cada
    #:   `replay_period` passos, então um bloco de coleta insere `num_envs` sequências;
    #: * *sample* — `sample(batch_size)` tira `batch_size` sequências por atualização.
    #:
    #: Logo `SPI = train_steps · batch_size / num_envs`, e com `batch_size = num_envs` o
    #: `train_steps` **é** o SPI. A Figura 15 varre exatamente este eixo (3, 6, 10) e mede
    #: 6 bem acima de 3 em eficiência de amostra; 10 só perde em tempo de parede, que não é
    #: o eixo deste repositório — aqui o contrato iguala **passos de ambiente**.
    #:
    #: A versão anterior desta conta dividia por `batch_size · trace_length`, contando
    #: transições dos dois lados. Parece equivalente e não é: as janelas se **sobrepõem**
    #: (`trace_length` 160, `replay_period` 80), então cada transição entra em duas, e a
    #: razão em transições sai `trace_length/replay_period = 2` vezes maior que a razão em
    #: sequências. Com `replay_ratio = 6,0` aquela conta dava `train_steps = 3`, isto é
    #: **SPI 3** — o braço que a Figura 15 usa como o ruim. Ver `docs/MEME.md` §8.
    replay_ratio: float = 6.0
    train_steps: int = None
    #: `Priority Exponent`, `Importance Sampling Exponent`, `Max Priority Weight`.
    prioridade_alpha: float = 0.6
    prioridade_beta0: float = 0.4
    prioridade_eta: float = 0.9
    warmup_steps: int = 50_000

    # ------------------------------------------------------------- bandit
    bandit_beta: float = 1.0
    bandit_epsilon: float = 0.5
    bandit_gamma: float = 0.999

    # ---------------------------------------------------------------- NGU
    #: `False` zera `r_i` e a família colapsa em 16 descontos diferentes — é a ablação que
    #: separa "a família explora" de "a família só varia o horizonte".
    ngu: bool = True
    #: `RND Scale` e `RND Clip Threshold` (o `L` da eq. 12).
    rnd_escala: float = 0.5
    rnd_clip: float = 5.0
    rnd_dim: int = 64
    #: `AP Embedding Size`.
    ap_dim: int = 32
    #: Constantes do NGU (Badia et al., 2019) — não estão na Tabela 2 do MEME.
    knn_k: int = 10
    knn_c: float = 1e-3
    knn_eps: float = 1e-3
    knn_xi: float = 8e-3
    knn_sim_max: float = 8.0
    #: Capacidade da memória episódica, **por ambiente**. O NGU não a limita — a memória do
    #: episódio guarda tudo o que o episódio viu. Aqui ela é um anel: um estado revisitado
    #: mais de `memoria_episodica` passos depois volta a contar como novo. O motivo é custo,
    #: e o custo é linear na capacidade num k-NN que roda a **cada passo de cada episódio**,
    #: inclusive nos 1.000 do protocolo de avaliação. Com 512 e os 250 ambientes da
    #: avaliação são 8 M de operações por passo; o dobro disso dobra os dois.
    memoria_episodica: int = 512

    # ---------------------------------------------------------- otimização
    #: `RL Adam Learning Rate`, `AP`, `RND` e os decaimentos de peso da Tabela 2.
    lr: float = 3e-4
    lr_ap: float = 6e-4
    lr_rnd: float = 6e-4
    weight_decay: float = 0.05
    optimizer: str = "adamw"
    #: Não está na Tabela 2; 40 é o do R2D2.
    max_grad_norm: float = 40.0
    #: `Eval Parameter Discount η_eval` — a média móvel exponencial dos pesos que **joga**.
    eval_ema: float = 0.995
    #: `Value function rescaling` da Tabela 2.
    reescala_valor: bool = True

    canal_fome: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.n_politicas < 1:
            raise ValueError("n_politicas precisa ser ao menos 1")
        if self.replay_period > self.trace_length:
            raise ValueError(
                "replay_period maior que trace_length deixaria buracos entre as janelas: "
                "passos de ambiente que nunca entram em sequência nenhuma")
        if not 0.0 <= self.eta_mistura <= 1.0:
            raise ValueError("eta_mistura tem que estar em [0, 1]")
        if self.train_steps is None:
            # `SPI = amostras / inserções`, as duas em **sequências**: o bloco de coleta
            # insere `num_envs` janelas (uma por ambiente) e cada atualização amostra
            # `batch_size`. Ver a nota em `replay_ratio`.
            insercoes = self.num_envs
            self.train_steps = max(
                1, round(self.replay_ratio * insercoes / self.batch_size))

    @property
    def gamma(self):
        """O `γ` da política avaliada — o que o registro publica."""
        return float(familia_beta_gamma(self.n_politicas, self.beta_im, self.gamma_max,
                                        self.gamma_min)[1][self.indice_alvo])


class PoliticaMEME:
    """A política do MEME no formato que `snakeai.eval` consome, **com memória**.

    O `keras_policy` padrão assume uma rede sem estado: recebe `obs`, devolve logits. Aqui
    a ação depende de três coisas que `obs` não contém — o estado da LSTM, as features do
    passo anterior (Apêndice B.2) e a recompensa intrínseca do NGU —, e é por isso que
    existe esta classe.

    O contrato com `evaluate` tem três metades:

    * `__call__(obs, mask)` avança a LSTM um passo e devolve os logits do membro avaliado;
    * `apos_passo(acoes, done, rec)` recebe o que de fato aconteceu — a ação escolhida (que
      pode ter passado pelo filtro de segurança e não ser o argmax), onde o episódio
      terminou, para zerar o estado e a memória episódica ali, e a **recompensa**, que é uma
      das features do próximo passo;
    * `reiniciar()` esvazia tudo na entrada de cada avaliação.

    **Ela calcula o NGU**, como os *evaluators* do Apêndice D (*"Obtain `x_t` and
    `r_t^NGU` from the inference model"*). Sai mais caro que uma política sem memória — três
    redes por passo em vez de uma, mais o k-NN — e é o preço de medir a política que o
    agente de fato executa. Alimentar zeros nesses canais mediria uma política que nenhum
    passo do treino produziu.

    A régua de escala da memória episódica (`d̄²`) é **herdada** da memória de treino: ela
    não é estado de episódio (ver `MemoriaEpisodica`), e começar do 1,0 faria os primeiros
    episódios de cada avaliação serem medidos contra uma escala arbitrária.
    """

    def __init__(self, agente, modelo=None, indice=None):
        self.ag = agente
        self.modelo = modelo if modelo is not None else agente.model
        self.i = agente.indice_alvo if indice is None else int(indice)
        self.u = agente.cfg.unidades_lstm
        self.n = None
        self._grafo = tf.function(self._passo, reduce_retracing=True)

    def _passo(self, obs, extras, h, c, mask):
        lg, _, _, h2, c2 = self.modelo([obs, extras, h, c], training=False)
        lg = tf.where(mask, lg[:, self.i, :],
                      tf.fill(tf.shape(lg[:, self.i, :]), MASK_NEG))
        return lg, h2, c2

    def reiniciar(self):
        self.n = None

    def _garante(self, n):
        if self.n == n:
            return
        cfg = self.ag.cfg
        self.n = n
        self.h = tf.zeros([n, self.u])
        self.c = tf.zeros([n, self.u])
        self.extras = np.zeros((n, dim_extras(cfg.ap_dim)), dtype=np.float32)
        self.mem_ep = MemoriaEpisodica(n, cfg.ap_dim, capacidade=cfg.memoria_episodica,
                                       k=cfg.knn_k, c=cfg.knn_c, eps=cfg.knn_eps,
                                       xi=cfg.knn_xi, sim_max=cfg.knn_sim_max)
        self.mem_ep.d2_media[:] = float(np.mean(self.ag.mem_ep.d2_media))
        self._embed = np.zeros((n, cfg.ap_dim), dtype=np.float32)
        self._r = np.zeros((n, 3), dtype=np.float32)   # (r_ngu, r_rnd, r_ep)

    def __call__(self, obs, mask):
        self._garante(obs.shape[0])
        obs_t = tf.convert_to_tensor(obs, tf.float32)
        lg, h, c = self._grafo(obs_t, tf.convert_to_tensor(self.extras),
                               self.h, self.c, tf.convert_to_tensor(mask))
        self.h, self.c = h, c
        # o NGU **deste** passo vira feature do próximo, junto com o embedding
        self._embed, self._r = self.ag.componentes_ngu(
            obs_t, memoria=self.mem_ep, atualizar_stats=False)
        return lg.numpy()

    def apos_passo(self, acoes, done, rec=None):
        r_e = np.zeros(self.n, np.float32) if rec is None else np.asarray(rec, np.float32)
        self.extras = monta_extras(acoes, r_e, self._r[:, 0], self._r[:, 1],
                                   self._r[:, 2], self._embed)
        d = np.asarray(done, bool)
        if d.any():
            idx = np.nonzero(d)[0]
            self.extras[idx] = 0.0
            zerar = (1.0 - d.astype(np.float32))[:, None]
            self.h = self.h * zerar
            self.c = self.c * zerar
            self.mem_ep.reiniciar(idx)


class MEME(AgentBase):
    """O agente. `iterate()` = um bloco de coleta mais as atualizações que a `SPI` compra."""

    algo = "meme"

    def __init__(self, cfg: MEMEConfig = None, model=None, variant=None):
        cfg = cfg or MEMEConfig()
        super().__init__(cfg, variant=variant or self._variante(cfg))
        keras.utils.set_random_seed(cfg.seed)

        self.env = VecSnake(cfg.num_envs, cfg.board_size,
                            rng=np.random.default_rng(cfg.seed),
                            canal_fome=cfg.canal_fome)
        canais = self.env.n_channels
        P, U = cfg.n_politicas, cfg.unidades_lstm
        self.d_extras = dim_extras(cfg.ap_dim)

        betas, gammas = familia_beta_gamma(P, cfg.beta_im, cfg.gamma_max, cfg.gamma_min)
        self.betas, self.gammas = betas, gammas
        self.indice_alvo = int(range(P)[cfg.indice_alvo])
        # formas mínimas, para difundirem tanto sobre `(B, T, P)` quanto sobre `(B, P)`
        self._betas_tf = tf.constant(betas.reshape(P, 1), tf.float32)
        self._betas_r = tf.constant(betas.reshape(P), tf.float32)
        self._gammas_tf = tf.constant(gammas.reshape(P), tf.float32)

        def _rede():
            return build_meme(cfg.board_size, cfg.net, n_politicas=P, largura=cfg.largura,
                              unidades_lstm=U, canais=canais, dim_ap=cfg.ap_dim)

        #: A rede que **treina**, e as três peças dela — ver `snakeai/nets/meme.py`.
        self.online, self.enc, self.cel, self.cab = model or _rede()
        #: O centro da região de confiança do `A1`. Existe mesmo com bootstrap online.
        self.alvo, self.alvo_enc, self.alvo_cel, self.alvo_cab = _rede()
        #: Os pesos de **avaliação**: EMA da rede online com `η_eval`. O paper reporta os
        #: números destes pesos e continua **agindo** com a online, para a experiência ser
        #: mais variada; é por isso que `self.model` é este e não o `online` — `self.model`
        #: é o que vai para o `.keras`, para o TFLite e para a arena, e tem que ser o que
        #: produziu o número.
        self.model, self.eval_enc, self.eval_cel, self.eval_cab = _rede()
        #: A referência estável para o objeto de avaliação. `AgentBase.retomar` substitui
        #: `self.model` por um `.keras` recém-carregado; `on_model_reloaded` usa isto para
        #: copiar os pesos de volta e manter os submodelos que o learner conhece.
        self._modelo_eval = self.model
        self.alvo.set_weights(self.online.get_weights())
        self.model.set_weights(self.online.get_weights())
        # A EMA de `η_eval` casa `self.model.weights` com `self.online.weights` **por
        # posição**. As três saem do mesmo construtor, então a ordem bate — e esta linha é
        # o que acusa se um dia deixar de bater, em vez de a média misturar tensores.
        assert [tuple(w.shape) for w in self.model.weights] == \
               [tuple(w.shape) for w in self.online.weights], \
            "a ordem dos pesos divergiu entre a rede online e a de avaliação"

        self.rnd_alvo, self.rnd_preditor = build_rnd(cfg.board_size, canais,
                                                     dim=cfg.rnd_dim)
        self.ap_f, self.ap_clf = build_predicao_de_acao(cfg.board_size, canais,
                                                        dim=cfg.ap_dim)

        self.optimizer = self._novo_otimizador()
        self.opt_rnd = cria_otimizador("adam", cfg.lr_rnd)
        self.opt_ap = cria_otimizador("adamw", cfg.lr_ap, weight_decay=cfg.weight_decay)
        self.opt_rnd.build(self.rnd_preditor.trainable_variables)
        self.opt_ap.build(self.ap_f.trainable_variables + self.ap_clf.trainable_variables)

        self.memoria = SequenciaPriorizada(
            cfg.num_envs, cfg.memory_size, (cfg.board_size, cfg.board_size, canais),
            N_ACTIONS, comprimento=cfg.trace_length, periodo=cfg.replay_period,
            n_politicas=P, dim_extras=self.d_extras, dim_estado=U,
            alpha=cfg.prioridade_alpha, beta0=cfg.prioridade_beta0,
            eta_prioridade=cfg.prioridade_eta, seed=cfg.seed + 2)
        self.normalizador = NormalizadorTD(P, eps=cfg.sigma_eps,
                                           decaimento=cfg.sigma_decaimento)
        self.mab = BanditUCBDescontado(P, beta=cfg.bandit_beta, epsilon=cfg.bandit_epsilon,
                                       gamma=cfg.bandit_gamma,
                                       rng=np.random.default_rng(cfg.seed + 4))
        self.mem_ep = MemoriaEpisodica(cfg.num_envs, cfg.ap_dim,
                                       capacidade=cfg.memoria_episodica, k=cfg.knn_k,
                                       c=cfg.knn_c, eps=cfg.knn_eps, xi=cfg.knn_xi,
                                       sim_max=cfg.knn_sim_max)

        self.rng = np.random.default_rng(cfg.seed + 1)
        self.obs, self.mask = self.env.reset()
        #: Estado recorrente e features do passo anterior, **por ambiente**.
        self.h = tf.zeros([cfg.num_envs, U])
        self.c = tf.zeros([cfg.num_envs, U])
        self.extras = np.zeros((cfg.num_envs, self.d_extras), dtype=np.float32)
        #: Um braço por ambiente, trocado só no fim do episódio daquele ambiente — é o que o
        #: Apêndice D descreve ("at the beginning of each episode an actor will sample a
        #: policy index with which to act for the duration of the episode"). Trocar por
        #: iteração quebraria a atribuição de crédito do bandit.
        self.braco = self.mab.amostrar(cfg.num_envs).astype(np.int64)
        #: Passos desde a última comida, por ambiente. É a variável causal do teto deste
        #: agente e não era observável em execução nenhuma: `passos_por_episodio` dividido
        #: por `train_score_mean` dá a **média** de duas médias, que esconde a cauda — e a
        #: morte por fome é um evento de cauda, um trecho de busca que estourou o
        #: `starve_base + 2·comprimento`. Ver `docs/MEME.md` §8.
        self._desde_comida = np.zeros(cfg.num_envs, dtype=np.int32)
        #: Média e variância correntes do erro de RND — `μ_e` e `σ_e` das eqs. 11 e 13.
        self._rnd_media, self._rnd_var, self._rnd_n = 0.0, 1.0, 0
        #: O `σ_j` corrente da `B1`. Começa no piso: antes do primeiro lote não há erro de
        #: TD nenhum para estimar desvio padrão de, e o piso é o valor honesto.
        self._sigma = np.full(P, cfg.sigma_eps, dtype=np.float64)
        self._atualizacoes_alvo = 0
        self._recompila()

    def _recompila(self):
        self._grafo_atuar = tf.function(self._atuar, reduce_retracing=True)
        self._grafo_ngu = tf.function(self._ngu, reduce_retracing=True)
        self._grafo_treino = tf.function(self._treinar, reduce_retracing=True)
        self._grafo_intrinseco = tf.function(self._treinar_intrinseco,
                                             reduce_retracing=True)

    # ------------------------------------------------------------- identidade
    @staticmethod
    def _variante(cfg):
        """O que **desvia** do MEME oficial entra no nome. O padrão não ganha marca."""
        marcas = []
        if not cfg.bootstrap_online:
            marcas.append("alvo")
        if cfg.alpha_confianca <= 0:
            marcas.append("sem_confianca")
        if not cfg.normalizar_td:
            marcas.append("sem_norm")
        if cfg.eta_mistura >= 1.0:
            marcas.append("sem_mistura")
        if cfg.coef_destilacao <= 0:
            marcas.append("sem_destilacao")
        if not cfg.ngu:
            marcas.append("sem_ngu")
        if cfg.n_politicas != type(cfg).n_politicas:
            marcas.append(f"pop{cfg.n_politicas}")
        if cfg.kappa != type(cfg).kappa:
            marcas.append(f"kappa{cfg.kappa:g}")
        # Os três botões do §8. Nenhum era marcado, e os três mudam o agente o bastante
        # para que duas execuções com valores diferentes não possam dividir uma linha da
        # arena: `gamma_max` muda o horizonte da política **medida** (é o membro 0 que a
        # arena lê, e ele é o de maior γ por construção das eqs. 9 e 10), `epsilon_acao`
        # muda quanto do comportamento é ruído, e `replay_ratio` muda quantos passos de
        # gradiente o mesmo orçamento de ambiente compra.
        if cfg.gamma_max != type(cfg).gamma_max:
            marcas.append(f"gmax{cfg.gamma_max:g}")
        if cfg.epsilon_acao != type(cfg).epsilon_acao:
            marcas.append(f"eps{cfg.epsilon_acao:g}")
        if cfg.replay_ratio != type(cfg).replay_ratio:
            marcas.append(f"spi{cfg.replay_ratio:g}")
        if cfg.indice_alvo != type(cfg).indice_alvo:
            marcas.append(f"alvo{cfg.indice_alvo}")
        return "+".join([cfg.net] + marcas)

    def _novo_otimizador(self):
        opt = cria_otimizador(self.cfg.optimizer, self.cfg.lr,
                              clipnorm=self.cfg.max_grad_norm,
                              weight_decay=self.cfg.weight_decay)
        opt.build(self.online.trainable_variables)
        return opt

    def on_model_reloaded(self):
        """`retomar()` carrega um `.keras` **novo** em `self.model` — e este agente conhece
        os submodelos do objeto antigo, que é como o learner evita rodar o tronco `T` vezes.

        Em vez de adotar o objeto carregado, copiam-se os pesos dele para o que já existe e
        `self.model` volta a apontar para o de sempre. Os pesos são os mesmos; o que se
        preserva são as referências para `eval_enc`/`eval_cel`/`eval_cab`.
        """
        carregado = self.model
        self.model = self._modelo_eval
        if carregado is not self.model:
            self.model.set_weights(carregado.get_weights())
        self.optimizer = self._novo_otimizador()
        self._recompila()

    def modelos_extra(self):
        """Sem estes, o `.keras` da pasta da execução não reproduz o treino.

        `self.model` é a **média de avaliação**: joga, é exportada e é o número da arena.
        Quem treina é `online`; `alvo` é o centro da região de confiança do `A1`; as redes
        de RND e de predição de ação carregam a recompensa intrínseca inteira — e, desde o
        Apêndice B.2, também uma das features da rede principal. Retomar sem elas
        recomeçaria a exploração do zero com o `global_step` continuando a contar.
        """
        return {"online": self.online, "alvo": self.alvo,
                "rnd_alvo": self.rnd_alvo, "rnd_preditor": self.rnd_preditor,
                "ap_f": self.ap_f, "ap_clf": self.ap_clf}

    def otimizadores(self):
        """Três: o do `Q`, o do preditor de RND e o da predição de ação.

        Os dois últimos carregam a recompensa intrínseca inteira. Retomar com o momento
        deles zerado reinicia o transiente da exploração no meio do treino — e, no caso do
        RND, o erro de predição sobe de novo em toda parte, o que o agente lê como o mundo
        inteiro ter ficado novo.
        """
        return {"otimizador": self.optimizer, "rnd": self.opt_rnd, "ap": self.opt_ap}

    # --------------------------------------------------------------- política
    def politica_do_modelo(self, modelo):
        """`G(π_dist)` do membro `indice_alvo`, com memória — ver `PoliticaMEME`."""
        return PoliticaMEME(self, modelo=modelo)

    def politica(self):
        return PoliticaMEME(self)

    @contextlib.contextmanager
    def politica_de_checkpoint(self, tag="best"):
        """Joga pelo checkpoint trocando os pesos no lugar, e devolve como estavam.

        O caminho do `AgentBase` — carregar o `.keras` e embrulhar numa política — não serve
        aqui pelo mesmo motivo do DreamerV3: a política precisa das redes de RND e de
        predição de ação, que moram no `.npz` ao lado. A troca acontece sobre os próprios
        objetos, o que preserva as `tf.function` já traçadas; o `finally` garante que tudo
        volte ao estado do último passo, que é quem define a curva.
        """
        caminho, extra = self._caminho(tag, "keras"), self._caminho(tag, "npz")
        if not (os.path.exists(caminho) and os.path.exists(extra)):
            yield None
            return

        guardados = ([np.asarray(v) for v in self.model.weights], self._pesos_extra())
        try:
            self.model.set_weights(
                keras.models.load_model(caminho).get_weights())
            self._carregar_extra(tag)
            yield PoliticaMEME(self)
        finally:
            pesos_modelo, pesos_extra = guardados
            for v, w in zip(self.model.weights, pesos_modelo):
                v.assign(w)
            for nome, m in self.modelos_extra().items():
                for i, v in enumerate(m.weights):
                    valor = pesos_extra.get(f"{nome}/{i}")
                    if valor is not None:
                        v.assign(valor)

    # ---------------------------------------------------------------- atuação
    def _atuar(self, obs, extras, h, c, mask):
        """Um passo da rede **online**, que é quem age (Apêndice D)."""
        lg, _, _, h2, c2 = self.online([obs, extras, h, c], training=False)
        lg = tf.where(mask[:, None, :], lg, tf.fill(tf.shape(lg), MASK_NEG))
        return lg, h2, c2

    def _ngu(self, obs):
        """O *embedding* de predição de ação e o erro de RND, num grafo só."""
        embed = self.ap_f(obs, training=False)
        err = tf.reduce_mean(
            tf.square(self.rnd_preditor(obs, training=False)
                      - self.rnd_alvo(obs, training=False)), axis=-1)
        return embed, err

    def componentes_ngu(self, obs, memoria=None, atualizar_stats=True):
        """`(embed, [r_NGU, r_RND, r_episódica])` para um lote de observações.

        Público porque a política de avaliação usa exatamente o mesmo caminho que a coleta —
        é isso que faz o número medido corresponder à política treinada.

        Os dois parâmetros são o que separa **medir** de **treinar**, e omiti-los foi um
        defeito de verdade enquanto durou:

        * `memoria` — a avaliação tem a **dela**. Usar a do treino faria os 1.000 episódios
          do protocolo escreverem na memória episódica dos 64 ambientes de coleta, e a
          novidade que o agente vê durante o treino passaria a depender de quantas vezes ele
          foi avaliado;
        * `atualizar_stats` — `μ_e` e `σ_e` do RND são estimados sobre o que o **ator** vê.
          Deixar a avaliação movê-los é a mesma contaminação na outra direção.
        """
        embed, err = self._grafo_ngu(obs)
        r_ngu, r_ep, r_rnd = self._novidade(embed.numpy(), err.numpy(),
                                            memoria if memoria is not None else self.mem_ep,
                                            atualizar_stats)
        return embed.numpy(), np.stack([r_ngu, r_rnd, r_ep], axis=1)

    def _novidade(self, embed, err, memoria, atualizar_stats=True):
        """`r^NGU_t = r^ep_t · min(max(α_t, 1), L)` — eq. 12, com `α` das eqs. 11 e 13.

        Devolve `(r_NGU, r_episódica, r_RND)`; as duas últimas entram nas features do
        Apêndice B.2, e `r^RND = err/σ_e` é a eq. 11 literal.

        Sobre `α`: a eq. 13 impressa é `α = (err − μ_e)/σ_e`, que tem média zero — e a
        eq. 12 então faria `max(α, 1) = 1` em ~84% dos passos, deixando o modulador de longo
        prazo inerte quase sempre. O NGU, que o MEME cita como fonte do componente, escreve
        `α = 1 + (err − μ_e)/σ_e`. É essa a forma implementada aqui, e o `RND Scale = 0,5`
        da Tabela 2 é o multiplicador do desvio. Ver `docs/MEME.md` §6.
        """
        e = np.asarray(err, dtype=np.float64)
        if atualizar_stats:
            self._rnd_n += 1
            taxa = 1.0 / min(self._rnd_n, 10_000)
            d = e.mean() - self._rnd_media
            self._rnd_media += taxa * d
            self._rnd_var += taxa * (e.var() + d * d - self._rnd_var)
        sigma = max(np.sqrt(max(self._rnd_var, 0.0)), 1e-6)

        alfa = np.clip(1.0 + self.cfg.rnd_escala * (e - self._rnd_media) / sigma,
                       1.0, self.cfg.rnd_clip)
        r_ep = memoria.recompensa(embed)
        r_rnd = (e / sigma).astype(np.float32)
        if not self.cfg.ngu:
            return (np.zeros_like(r_ep), r_ep, r_rnd)
        return ((r_ep * alfa).astype(np.float32), r_ep, r_rnd)

    def collect(self):
        """Um bloco de `replay_period` passos em todos os ambientes."""
        cfg = self.cfg
        n = cfg.num_envs
        linhas = np.arange(n)
        scores, vitorias, r_int = [], 0, []

        # As três componentes do NGU, separadas. `r_intrinseco` sozinho é a soma já
        # combinada, e com ela não se distingue a memória episódica saturando no
        # `knn_sim_max` do preditor de RND convergindo — dois diagnósticos opostos com a
        # mesma curva. Custa três médias por bloco.
        comp_rnd, comp_ep, gaps = [], [], []

        for _ in range(cfg.replay_period):
            obs_t = tf.convert_to_tensor(self.obs)
            logits, h2, c2 = self._grafo_atuar(
                obs_t, tf.convert_to_tensor(self.extras), self.h, self.c,
                tf.convert_to_tensor(self.mask))
            lg = logits.numpy()[linhas, self.braco]

            acoes = lg.argmax(axis=-1).astype(np.int32)
            # `G_ε(π_dist)`: o paper age pela gulosa da política destilada, com o mesmo `ε`
            # minúsculo que regulariza os logits. Quem explora é `β_j·r_i` e a família.
            if cfg.epsilon_acao > 0.0:
                troca = self.rng.random(n) < cfg.epsilon_acao
                for i in np.nonzero(troca)[0]:
                    validas = np.nonzero(self.mask[i])[0]
                    if validas.size:
                        acoes[i] = self.rng.choice(validas)

            embed, comp = self.componentes_ngu(obs_t)
            r_i = comp[:, 0]
            r_int.append(float(r_i.mean()))
            comp_rnd.append(float(comp[:, 1].mean()))
            comp_ep.append(float(comp[:, 2].mean()))

            obs_ant, mask_ant, extras_ant = self.obs, self.mask, self.extras
            estado_ant = np.stack([self.h.numpy(), self.c.numpy()], axis=1)
            score_ant = self.env.score.copy()
            self.obs, self.mask, rec, done, info = self.env.step(acoes)

            # `env.score` já voltou a zero nos ambientes que terminaram, então a comparação
            # só vale onde o episódio continua. Um episódio que termina comendo perde o
            # último intervalo, que é o desfecho **bom** e o que menos interessa medir aqui.
            self._desde_comida += 1
            comeu = (~done) & (self.env.score > score_ant)
            if comeu.any():
                gaps.extend(self._desde_comida[comeu].tolist())
                self._desde_comida[comeu] = 0
            # Fronteira de episódio zera o relógio sem registrar: o trecho pendente na hora
            # da morte é censurado à direita, e contá-lo como se fosse um intervalo
            # completo puxaria a média para baixo justamente nos episódios que morreram de
            # fome — o contrário do que a métrica existe para mostrar.
            if done.any():
                self._desde_comida[done] = 0

            boot = np.zeros((n, cfg.n_politicas), dtype=np.float32)
            ti = info["trunc_idx"]
            if ti.size:
                boot[ti] = self._valor_final(info["final_obs"], info["final_mask"],
                                             h2.numpy()[ti], c2.numpy()[ti],
                                             extras_ant[ti], acoes[ti], rec[ti], comp[ti],
                                             embed[ti])

            self.memoria.add(obs_ant, acoes, rec, r_i, 1.0 - done.astype(np.float32),
                             mask_ant, self.braco, boot, extras=extras_ant,
                             estado=estado_ant)
            self.registra_fim(info)
            self.global_step += n

            # o que entra no próximo passo: features do Apêndice B.2 e o estado da LSTM
            self.extras = monta_extras(acoes, rec, r_i, comp[:, 1], comp[:, 2], embed)
            zerar = tf.constant((1.0 - done.astype(np.float32))[:, None], tf.float32)
            self.h, self.c = h2 * zerar, c2 * zerar

            fim = np.nonzero(done)[0]
            if fim.size:
                self.extras[fim] = 0.0
                # o retorno **não descontado** do episódio é o score, que é o que a arena
                # mede e o que o Apêndice E manda entregar ao bandit
                self.mab.registrar_lote(self.braco[fim], info["scores"])
                self.braco[fim] = self.mab.amostrar(fim.size)
                self.mem_ep.reiniciar(fim)
                scores.extend(info["scores"].tolist())
                vitorias += info["wins"]

        self.episodes += len(scores)
        # As três chaves saem **sempre**, com `nan` no bloco sem comida nenhuma, e não só
        # quando há o que medir. A curva registra a iteração que calha de cruzar o limiar
        # do log, não uma média do bloco: uma chave condicional apareceria e sumiria
        # conforme o sorteio, e uma coluna intermitente é indistinguível de uma coluna que
        # deixou de ser gravada — que é exatamente o buraco que a autópsia do §8 encontrou.
        g = np.asarray(gaps, dtype=np.float32)
        extra = {
            "r_rnd": float(np.mean(comp_rnd)) if comp_rnd else float("nan"),
            "r_episodica": float(np.mean(comp_ep)) if comp_ep else float("nan"),
            "comidas": int(g.size),
            "passos_por_comida": float(g.mean()) if g.size else float("nan"),
            "passos_por_comida_p95": (float(np.percentile(g, 95)) if g.size
                                      else float("nan")),
        }
        return scores, vitorias, float(np.mean(r_int)) if r_int else 0.0, extra

    def _valor_final(self, obs, mask, h, c, extras_ant, acoes, rec, comp, embed):
        """`γ_j·V_j(s_final)` `(m, P)` dos ambientes truncados por fome.

        A outra metade do tratamento de truncamento (`AgentBase.bootstrap_truncados`),
        generalizada para a família: o truncamento é o mesmo para as 16 políticas, o valor
        do estado final não é. O estado recorrente e as features usados aqui são os que a
        política **teria** no passo seguinte, e não os do passo atual — é esse o estado em
        que o episódio continuaria.
        """
        extras = monta_extras(acoes, rec, comp[:, 0], comp[:, 1], comp[:, 2], embed)
        lg, q_e, q_i, _, _ = self.online(
            [tf.convert_to_tensor(obs), tf.convert_to_tensor(extras),
             tf.convert_to_tensor(h), tf.convert_to_tensor(c)], training=False)
        lg = tf.where(tf.convert_to_tensor(mask)[:, None, :], lg,
                      tf.fill(tf.shape(lg), MASK_NEG))
        q = q_e + tf.constant(self.betas.reshape(-1, 1), tf.float32) * q_i
        if self.cfg.reescala_valor:
            q = h_inversa(q)
        pi = tf.nn.softmax(lg / self.cfg.tau_dist, axis=-1)
        v = tf.reduce_sum(pi * q, axis=-1)
        return (v * tf.constant(self.gammas.reshape(-1), tf.float32)).numpy()

    # ------------------------------------------------------------------ learner
    def _desenrola(self, enc, cel, cab, obs, extras, first, h0, c0, treino):
        """Desenrola a rede sobre uma janela `(B, T, ...)`. Devolve `(logits, q_e, q_i)`.

        O laço é só sobre a `LSTMCell`: o encoder e as cabeças rodam **uma vez** sobre
        `(B·T, ...)`, que é onde estão 95% das operações. Rodar o modelo composto `T` vezes
        daria o mesmo resultado e multiplicaria por `T` os lançamentos de kernel do tronco.

        `first` zera `(h, c)` nas fronteiras de episódio dentro da janela — é o que permite
        as sequências atravessarem episódios sem a memória atravessar junto. O primeiro
        passo não precisa dele: o estado guardado no replay já é o certo para ali.
        """
        B = tf.shape(obs)[0]
        T = obs.shape[1]
        P, A = self.cfg.n_politicas, N_ACTIONS

        feat = enc([tf.reshape(obs, (-1, *obs.shape[2:])),
                    tf.reshape(extras, (-1, self.d_extras))], training=treino)
        dim_feat = feat.shape[-1]
        feat_t = tf.reshape(feat, (B, T, dim_feat))

        h, c = h0, c0
        hs = []
        for t in range(T):
            manter = 1.0 - first[:, t:t + 1]
            h, c = cel([feat_t[:, t], h * manter, c * manter], training=treino)
            hs.append(h)
        h_seq = tf.reshape(tf.stack(hs, axis=1), (-1, tf.shape(h0)[-1]))

        lg, q_e, q_i = cab([feat, h_seq], training=treino)
        forma = (B, T, P, A)
        return (tf.reshape(lg, forma), tf.reshape(q_e, forma), tf.reshape(q_i, forma))

    def _treinar(self, obs, extras, act, mask, r_e, r_i, cont, boot, pol, h0, c0,
                 pesos, sigma):
        """Um passo de gradiente. Devolve `(delta, delta_normalizado, um_hot, diagnósticos)`.

        A ordem importa e é a do paper: o retorno sai da rede **online** (`A1`), com traços
        do Soft Watkins sob a política **destilada** (`A2` + `D`); o erro de TD é dividido
        por `σ_j` (`B1`); a região de confiança decide quais passos entram (`A1`); e a perda
        final mistura a política de comportamento com a média das 16 (`B2`).
        """
        cfg = self.cfg
        B = tf.shape(obs)[0]
        P, A = cfg.n_politicas, N_ACTIONS

        #: `first_t = 1 − cont_{t−1}`: o passo `t` começa um episódio novo se o anterior o
        #: terminou. O primeiro da janela nunca é fronteira — o estado guardado já é o dele.
        first = tf.concat([tf.zeros_like(cont[:, :1]), 1.0 - cont[:, :-1]], axis=1)

        mask4 = tf.tile(mask[:, :, None, :], [1, 1, P, 1])
        # O alvo desenrola **sem** profundidade estocástica (`training=False`): ele é a
        # referência da região de confiança e da restrição de KL, e uma referência que
        # sorteia um membro do conjunto a cada atualização mediria a variância do conjunto
        # em vez da distância entre as duas redes. A online desenrola com ela ligada, que é
        # o `C1`. Os dois partem do **mesmo** estado guardado.
        lg_t, qe_t, qi_t = self._desenrola(self.alvo_enc, self.alvo_cel, self.alvo_cab,
                                           obs, extras, first, h0, c0, False)
        q_t = qe_t + self._betas_tf * qi_t

        with tf.GradientTape() as fita:
            lg_o, qe_o, qi_o = self._desenrola(self.enc, self.cel, self.cab,
                                               obs, extras, first, h0, c0, True)
            #: `C2`: a perda é sobre o `Q` **combinado**, não sobre as componentes.
            q_o = qe_o + self._betas_tf * qi_o

            # ---- alvo (sem gradiente): retorno Soft Watkins Q(λ)
            q_boot = q_o if cfg.bootstrap_online else q_t
            # Em espaço **real**, e não no transformado: a eq. 4 compara `Q(x,a_t)` com
            # `Q(x,a) − κ|Q(x,a)|`, e a tolerância é uma fração do valor. Medi-la depois de
            # `h`, que comprime a faixa, faria o mesmo `κ = 0,01` significar coisas
            # diferentes conforme a escala do retorno — que é exatamente o que ele existe
            # para não fazer. O retorno também é acumulado aqui, e só volta a `h` no alvo.
            q_real = h_inversa(q_boot) if cfg.reescala_valor else q_boot
            lg_pi = tf.where(mask4, lg_o, MASK_NEG)
            #: `π'_dist = softmax(log π_dist / τ)`; como `π_dist` já é uma softmax dos
            #: logits mascarados, isso é `softmax(logits/τ)` — a mesma distribuição.
            pi_linha = tf.nn.softmax(lg_pi / cfg.tau_dist, axis=-1)

            v = tf.reduce_sum(pi_linha * q_real, axis=-1)
            act_p = tf.tile(act[:, :, None], [1, 1, P])
            lambdas = coeficientes_soft_watkins(q_real, act_p, pi_linha, cfg.lam,
                                                cfg.kappa)
            rec = r_e[:, :, None] + self._betas_r * r_i[:, :, None] + boot
            g = soft_watkins(rec, v, cont[:, :, None], lambdas, self._gammas_tf)
            alvo_h = tf.stop_gradient(h_escala(g) if cfg.reescala_valor else g)

            # O **último passo da janela não tem retorno**: `G_{T-1} = V_{T-1}` ali é o
            # bootstrap da recursão, não uma estimativa. Incluí-lo na perda ensinaria
            # `Q(x, a_t) → E_π[Q(x, ·)]`, que não é alvo de nada. Fora da perda, fora da
            # prioridade e fora do `σ` do lote.
            q_tom_o = tf.gather(q_o, act_p[..., None], batch_dims=3)[..., 0][:, :-1]
            q_tom_t = tf.gather(q_t, act_p[..., None], batch_dims=3)[..., 0][:, :-1]
            alvo_h = alvo_h[:, :-1]

            delta = q_tom_o - alvo_h
            # `B1`: `σ_j = max(σ_j^corrente, σ_j^lote, ε)`. O termo do lote é medido aqui
            # dentro, sobre os erros de TD **deste** lote, e sem gradiente: ele é um
            # denominador, e deixá-lo derivável faria o otimizador reduzir a perda
            # inflando a própria escala.
            sigma_lote = tf.math.reduce_std(tf.stop_gradient(delta), axis=[0, 1])
            sigma_ef = tf.maximum(tf.maximum(sigma, sigma_lote), cfg.sigma_eps)
            delta_n = delta / sigma_ef if cfg.normalizar_td else delta
            if cfg.alpha_confianca > 0.0:
                confianca = regiao_de_confianca(tf.stop_gradient(q_tom_o), q_tom_t,
                                                alvo_h, sigma_ef, cfg.alpha_confianca)
            else:
                confianca = tf.ones_like(delta_n)

            perda_j = 0.5 * tf.square(delta_n) * confianca
            # ---- `B2`: mistura cruzada, eq. 5
            um_hot = tf.one_hot(pol, P, dtype=perda_j.dtype)[:, :-1]
            perda_mu = tf.reduce_sum(perda_j * um_hot, axis=-1)
            perda_media = tf.reduce_mean(perda_j, axis=-1)
            por_seq = tf.reduce_mean(
                cfg.eta_mistura * perda_mu + (1.0 - cfg.eta_mistura) * perda_media,
                axis=1)
            perda_q = tf.reduce_sum(por_seq * pesos) / tf.reduce_sum(pesos)

            # ---- `D`: destilação, eq. 8
            q_mask = tf.where(mask4, q_o, MASK_NEG)
            valida = tf.cast(mask4, q_o.dtype)
            uniforme = valida / tf.reduce_sum(valida, axis=-1, keepdims=True)
            alvo_pi = tf.stop_gradient(
                (1.0 - cfg.epsilon_dist) * tf.one_hot(tf.argmax(q_mask, axis=-1), A,
                                                      dtype=q_o.dtype)
                + cfg.epsilon_dist * uniforme)
            logp = tf.nn.log_softmax(lg_pi, axis=-1) * valida
            logp_t = tf.nn.log_softmax(tf.where(mask4, lg_t, MASK_NEG), axis=-1) * valida
            p_t = tf.exp(logp_t) * valida
            kl = tf.reduce_sum(p_t * (logp_t - logp), axis=-1)
            passa = tf.cast(kl <= cfg.kl_max, logp.dtype)
            perda_pi_t = -tf.reduce_sum(alvo_pi * logp, axis=-1) * passa
            por_seq_pi = tf.reduce_mean(perda_pi_t, axis=[1, 2])
            perda_pi = tf.reduce_sum(por_seq_pi * pesos) / tf.reduce_sum(pesos)

            perda = perda_q + cfg.coef_destilacao * perda_pi

        grads = fita.gradient(perda, self.online.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.online.trainable_variables))

        # ---- `η_eval`: os pesos que jogam são a média móvel dos que treinam
        for w_eval, w_online in zip(self.model.weights, self.online.weights):
            w_eval.assign(cfg.eval_ema * w_eval + (1.0 - cfg.eval_ema) * w_online)

        diag = {
            "perda_q": perda_q, "perda_pi": perda_pi,
            "lambda_medio": tf.reduce_mean(lambdas) / max(cfg.lam, 1e-8),
            "confianca_frac": tf.reduce_mean(confianca),
            "kl_frac": tf.reduce_mean(passa),
            "kl_media": tf.reduce_mean(kl),
            "q_medio": tf.reduce_mean(q_tom_o),
            "sigma_lote": tf.reduce_mean(sigma_lote),
            "grad_norm": tf.linalg.global_norm([g for g in grads if g is not None]),
        }
        return delta, delta_n, um_hot, diag

    def _treinar_intrinseco(self, obs, act, cont):
        """RND e predição de ação, sobre o mesmo lote. Perdas e otimizadores separados.

        São duas redes que não têm nada a ver com o gradiente do `Q` — o Apêndice A lhes dá
        learning rates próprios (6×10⁻⁴ contra 3×10⁻⁴) — e misturá-las na mesma perda faria
        o decaimento de peso do `Q` agir sobre um preditor de RND, que é onde regularizar é
        exatamente o contrário do que se quer.
        """
        plano = tf.reshape(obs, (-1, *obs.shape[2:]))
        with tf.GradientTape() as fita:
            perda_rnd = tf.reduce_mean(
                tf.square(self.rnd_preditor(plano, training=True)
                          - self.rnd_alvo(plano, training=False)))
        g = fita.gradient(perda_rnd, self.rnd_preditor.trainable_variables)
        self.opt_rnd.apply_gradients(zip(g, self.rnd_preditor.trainable_variables))

        # pares `(x_t, x_{t+1})` que não atravessam fim de episódio
        o0 = tf.reshape(obs[:, :-1], (-1, *obs.shape[2:]))
        o1 = tf.reshape(obs[:, 1:], (-1, *obs.shape[2:]))
        a0 = tf.reshape(act[:, :-1], (-1,))
        peso = tf.reshape(cont[:, :-1], (-1,))
        vars_ap = self.ap_f.trainable_variables + self.ap_clf.trainable_variables
        with tf.GradientTape() as fita:
            logits = self.ap_clf([self.ap_f(o0, training=True),
                                  self.ap_f(o1, training=True)], training=True)
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=a0, logits=logits)
            perda_ap = tf.reduce_sum(ce * peso) / tf.maximum(tf.reduce_sum(peso), 1.0)
        g = fita.gradient(perda_ap, vars_ap)
        self.opt_ap.apply_gradients(zip(g, vars_ap))
        return perda_rnd, perda_ap

    def update(self):
        """Uma atualização: amostra, treina, renormaliza, reprioriza."""
        cfg = self.cfg
        lote, slots, pesos = self.memoria.sample(cfg.batch_size, beta=self.beta_pri())

        obs = tf.convert_to_tensor(lote["obs"])
        act = tf.convert_to_tensor(lote["act"].astype(np.int32))
        cont = tf.convert_to_tensor(lote["cont"])

        # A metade **corrente** de `σ_j`. A metade do lote é medida dentro do grafo, sobre
        # os erros de TD deste lote — ver `NormalizadorTD.corrigida`.
        sigma = tf.constant(self.normalizador.corrigida().reshape(1, 1, -1), tf.float32)
        delta, delta_n, um_hot, diag = self._grafo_treino(
            obs, tf.convert_to_tensor(lote["extras"]), act,
            tf.convert_to_tensor(lote["mask"]),
            tf.convert_to_tensor(lote["r_e"]), tf.convert_to_tensor(lote["r_i"]),
            cont, tf.convert_to_tensor(lote["boot"]),
            tf.convert_to_tensor(lote["pol"].astype(np.int32)),
            tf.convert_to_tensor(lote["h0"]), tf.convert_to_tensor(lote["c0"]),
            tf.convert_to_tensor(pesos), sigma)

        self._sigma = self.normalizador.atualizar(delta.numpy())
        self._grafo_intrinseco(obs, act, cont)

        # ---- prioridades: a mesma mistura da perda, e a mesma da eq. 5. Priorizar só pela
        # política de comportamento pagaria a mistura cruzada no gradiente e não na fila.
        # `delta_n` já vem sem o último passo da janela — ver `_treinar`.
        dn = np.abs(delta_n.numpy())
        oh = um_hot.numpy()
        por_passo = (cfg.eta_mistura * (dn * oh).sum(-1)
                     + (1.0 - cfg.eta_mistura) * dn.mean(-1))
        self.memoria.update_priorities(
            slots, SequenciaPriorizada.prioridade_da_sequencia(por_passo,
                                                              cfg.prioridade_eta))

        self._atualizacoes_alvo += 1
        if self._atualizacoes_alvo % cfg.alvo_periodo == 0:
            self.alvo.set_weights(self.online.get_weights())
        return {k: float(v.numpy()) for k, v in diag.items()}

    def beta_pri(self):
        """`β` da correção de importância, de `beta0` a 1 ao longo do orçamento."""
        return self.linear(self.cfg.prioridade_beta0, 1.0)

    # -------------------------------------------------------------------- laço
    def iterate(self):
        cfg = self.cfg
        scores, vitorias, r_int, extra = self.collect()

        diag, n = {}, 0
        if (self.global_step >= cfg.warmup_steps
                and self.memoria.pronto(cfg.batch_size)):
            for _ in range(cfg.train_steps):
                d = self.update()
                for k, v in d.items():
                    diag[k] = diag.get(k, 0.0) + v
                n += 1
        if n:
            diag = {k: v / n for k, v in diag.items()}

        mab = self.mab.resumo()
        topo = int(mab["mab_braco_top"])

        return {
            "train_score_mean": float(np.mean(scores)) if scores else None,
            "n_episodes": len(scores),
            "vitorias": vitorias,
            "atualizacoes": n,
            "r_intrinseco": r_int,
            "sigma_medio": float(np.mean(self._sigma)),
            "beta_pri": self.beta_pri(),
            "janelas": len(self.memoria),
            # O β que o bandit de fato está pedindo, e o γ que vem amarrado a ele pelas
            # eqs. 9 e 10. `mab_braco_top` sozinho é um índice, e um índice não diz que
            # duas sementes foram para lados opostos da família: a auditoria das três
            # execuções de setembro achou braços 0, 12 e 2, com `β` variando 70 vezes e o
            # score dentro de 0,8 ponto. Ver `docs/MEME.md` §8.
            "beta_top": float(self.betas[topo]),
            "gamma_top": float(self.gammas[topo]),
            **extra,
            **diag,
            **mab,
        }

    # -------------------------------------------------------------- checkpoint
    def salvar(self, tag="last"):
        """O estado que não mora em peso nenhum vai junto — senão retomar reinicia a
        exploração e o denominador da `B1` com o `global_step` continuando a contar."""
        super().salvar(tag)
        caminho = self._caminho(tag, "json")
        with open(caminho, encoding="utf-8") as f:
            estado = json.load(f)
        estado["meme"] = {
            "normalizador": self.normalizador.estado(),
            "sigma": self._sigma.tolist(),
            "bandit": {"contagens": self.mab.contagens.tolist(),
                       "somas": self.mab.somas.tolist(),
                       "somas2": self.mab.somas2.tolist(),
                       "puxadas": self.mab.puxadas_totais.tolist()},
            "rnd": [self._rnd_media, self._rnd_var, self._rnd_n],
            "braco": self.braco.tolist(),
            "atualizacoes_alvo": self._atualizacoes_alvo,
            "d2_media": self.mem_ep.d2_media.tolist(),
        }
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(estado, f, ensure_ascii=False)

    def retomar(self, tag="last", verbose=True):
        if not super().retomar(tag, verbose):
            return False
        with open(self._caminho(tag, "json"), encoding="utf-8") as f:
            m = json.load(f).get("meme") or {}
        if not m:
            return True
        self.normalizador.carregar(m.get("normalizador"))
        self._sigma = np.asarray(m["sigma"], dtype=np.float64)
        b = m.get("bandit") or {}
        if b:
            self.mab.contagens = np.asarray(b["contagens"], dtype=np.float64)
            self.mab.somas = np.asarray(b["somas"], dtype=np.float64)
            self.mab.somas2 = np.asarray(b["somas2"], dtype=np.float64)
            self.mab.puxadas_totais = np.asarray(b["puxadas"], dtype=np.int64)
        self._rnd_media, self._rnd_var, self._rnd_n = m["rnd"]
        self.braco = np.asarray(m["braco"], dtype=np.int64)
        self._atualizacoes_alvo = int(m.get("atualizacoes_alvo", 0))
        if m.get("d2_media"):
            self.mem_ep.d2_media = np.asarray(m["d2_media"], dtype=np.float64)
        return True
