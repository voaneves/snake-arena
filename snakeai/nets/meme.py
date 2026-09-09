"""A rede do MEME — tronco, features não-visuais, núcleo LSTM e `N` conjuntos de cabeças.

A Figura 2 do paper, e os Apêndices B.1 a B.4, desenham isto:

```
 board ──► tronco ─┐
                   ├─► concat ──► LSTM ──┬──► concat(entrada, saída) ─┬─► Q_e  (B, N, A)
extras ──► Dense ──┘        (núcleo)     │                            ├─► Q_i  (B, N, A)
                                         └────────────────────────────┴─► π_dist (B, N, A)
```

Três submodelos, e a divisão não é estética
-------------------------------------------
`build_meme` devolve o modelo de **um passo** e as três peças que o compõem, porque o
learner precisa das peças separadas para não pagar o preço da recorrência onde ela não
existe:

* `encoder` — `[board, extras] → feat`. Não depende do passo anterior, então roda **uma
  vez** sobre a sequência inteira achatada em `(B·T, ...)`;
* `celula` — `[feat, h, c] → [h', c']`. É a única coisa que precisa de um laço sobre `T`,
  e é uma `LSTMCell`: barata o bastante para 160 iterações não pesarem;
* `cabecas` — `[feat, h] → [logits, q_e, q_i]`. Também roda uma vez sobre `(B·T, ...)`.

Rodar o modelo composto `T` vezes daria o mesmo resultado e multiplicaria por `T` o número
de lançamentos de kernel do tronco e das cabeças, que é onde estão 95% das operações.

O modelo composto é `self.model`: é ele que joga, que vai para o `.keras` e que a arena
publica. As três peças compartilham as **mesmas camadas** que ele — são vistas do mesmo
grafo, não cópias —, então treinar pelas peças treina o composto.

As features não-visuais (Apêndice B.2)
--------------------------------------
`DIM_EXTRAS` é o vetor que entra junto com o tabuleiro, e a ordem está fixada em
`FATIAS_EXTRAS` para o agente e a rede não discordarem em silêncio:

| fatia | o que é |
|---|---|
| `0:3`   | ação anterior, one-hot |
| `3:4`   | recompensa extrínseca anterior |
| `4:5`   | recompensa intrínseca `r^NGU` anterior |
| `5:6`   | componente RND anterior |
| `6:7`   | componente episódica anterior |
| `7:7+d` | *embedding* de predição de ação `f(x_{t-1})` |

O paper pede um *embedding* de tamanho 32 para a ação anterior. Com **três** ações, uma
tabela de lookup `3×32` e uma `Dense(32)` sobre o one-hot são literalmente a mesma
operação — e o one-hot é o que cabe num vetor de floats único, que é o que permite ao
modelo ter uma entrada `extras` em vez de duas. A projeção acontece dentro do encoder,
junto com o resto: *"fed into a single linear layer of size 256 and activation and then
concatenated with the output of the torso"*.

Por que a saída de política vem primeiro
----------------------------------------
`snakeai.eval.keras_policy` e `snakeai.export` leem `saida[0]` como "a política". A ordem
`[logits, q_e, q_i, h, c]` é o que faz a exportação funcionar sem um caso especial.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers

from ..env.vec_snake import N_ACTIONS, N_CHANNELS
from .heads import CentraNaMedia
from .nfnet import ConvPadronizada, DensaPadronizada
from .registry import build_backbone

__all__ = ["build_meme", "build_rnd", "build_predicao_de_acao", "dim_extras",
           "FATIAS_EXTRAS", "DIM_AP_PADRAO"]

#: `AP Embedding Size` da Tabela 2.
DIM_AP_PADRAO = 32

#: Onde cada pedaço do vetor `extras` mora. O agente monta, a rede consome, e este
#: dicionário é o contrato entre os dois — trocar a ordem em um dos lados sem o outro é um
#: erro que não levanta exceção nenhuma, só treina pior.
FATIAS_EXTRAS = {
    "acao_anterior": (0, N_ACTIONS),
    "r_extrinseca": (N_ACTIONS, N_ACTIONS + 1),
    "r_ngu": (N_ACTIONS + 1, N_ACTIONS + 2),
    "r_rnd": (N_ACTIONS + 2, N_ACTIONS + 3),
    "r_episodica": (N_ACTIONS + 3, N_ACTIONS + 4),
    "embed_ap": (N_ACTIONS + 4, None),
}


def dim_extras(dim_ap=DIM_AP_PADRAO, n_actions=N_ACTIONS):
    """O tamanho do vetor de features não-visuais."""
    return int(n_actions) + 4 + int(dim_ap)


def _cabeca_dueling(z, largura, n_politicas, n_actions, nome):
    """Dueling com `N` conjuntos: `(B, N, A)`.

    Duas camadas ocultas, como o Apêndice B.4 pede. A subtração da média é ao longo do eixo
    das **ações** — a decomposição `V + A` é por política, e centrar no eixo errado
    misturaria membros da família.
    """
    h = DensaPadronizada(largura, ativacao="relu", name=f"{nome}_h1")(z)
    h = DensaPadronizada(largura, ativacao="relu", name=f"{nome}_h2")(h)

    a = layers.Dense(n_politicas * n_actions, name=f"{nome}_a",
                     kernel_initializer=keras.initializers.Orthogonal(gain=0.01))(h)
    a = layers.Reshape((n_politicas, n_actions), name=f"{nome}_a_r")(a)
    a = CentraNaMedia(eixo=-1, name=f"{nome}_center")(a)

    v = layers.Dense(n_politicas, name=f"{nome}_v",
                     kernel_initializer=keras.initializers.Orthogonal(gain=0.01))(h)
    v = layers.Reshape((n_politicas, 1), name=f"{nome}_v_r")(v)
    return layers.Add(name=f"{nome}_q")([v, a])


def build_meme(board_size=10, net="nfnet_small", n_politicas=16, largura=192,
               unidades_lstm=192, n_actions=N_ACTIONS, canais=N_CHANNELS,
               dim_ap=DIM_AP_PADRAO, nome=None):
    """A rede do MEME. Devolve `(modelo, encoder, celula, cabecas)`.

    `modelo` recebe `[board, extras, h, c]` e devolve `[logits, q_e, q_i, h', c']`, cada
    saída de valor com forma `(B, N, A)`. As outras três são vistas das mesmas camadas —
    ver o docstring do módulo.
    """
    d_extras = dim_extras(dim_ap, n_actions)

    # ------------------------------------------------------------------ encoder
    board = keras.Input(shape=(board_size, board_size, canais), name="board")
    extras = keras.Input(shape=(d_extras,), name="extras")

    x, canonico = build_backbone(board, net)
    if len(x.shape) == 4:
        # 1×1 + achatamento, como em `build_actor_critic` — mas sem `GroupNormalization`:
        # daqui para a frente a rede é do MEME, e o que é do MEME não normaliza (`C1`).
        x = ConvPadronizada(8, 1, name="proj_c")(x)
        x = layers.Activation("relu", name="proj_a")(x)
        x = layers.Flatten(name="proj_f")(x)
    x = DensaPadronizada(largura, ativacao="relu", name="proj_d")(x)

    e = DensaPadronizada(largura, ativacao="relu", name="extras_d")(extras)
    feat_saida = layers.Concatenate(name="feat")([x, e])
    encoder = keras.Model([board, extras], feat_saida, name="meme_encoder")

    # -------------------------------------------------------------------- núcleo
    dim_feat = int(feat_saida.shape[-1])
    feat_in = keras.Input(shape=(dim_feat,), name="feat")
    h_in = keras.Input(shape=(unidades_lstm,), name="h")
    c_in = keras.Input(shape=(unidades_lstm,), name="c")
    lstm = layers.LSTMCell(unidades_lstm, name="lstm")
    _, [h_out, c_out] = lstm(feat_in, states=[h_in, c_in])
    celula = keras.Model([feat_in, h_in, c_in], [h_out, c_out], name="meme_celula")

    # ------------------------------------------------------------------ cabeças
    #: *"The output is then concatenated together with the core input and fed into the
    #: Action-Value and Policy heads"* — Apêndice B.3. É a conexão que dá às cabeças
    #: acesso ao presente sem passar pela memória.
    feat_c = keras.Input(shape=(dim_feat,), name="feat")
    h_c = keras.Input(shape=(unidades_lstm,), name="h")
    z = layers.Concatenate(name="nucleo")([feat_c, h_c])

    pi = DensaPadronizada(largura, ativacao="relu", name="pi_h1")(z)
    pi = DensaPadronizada(largura, ativacao="relu", name="pi_h2")(pi)
    pi = layers.Dense(n_politicas * n_actions, name="pi_d",
                      kernel_initializer=keras.initializers.Orthogonal(gain=0.01),
                      bias_initializer="zeros")(pi)
    logits = layers.Reshape((n_politicas, n_actions), name="logits")(pi)

    q_e = _cabeca_dueling(z, largura, n_politicas, n_actions, "qe")
    q_i = _cabeca_dueling(z, largura, n_politicas, n_actions, "qi")
    cabecas = keras.Model([feat_c, h_c], [logits, q_e, q_i], name="meme_cabecas")

    # ------------------------------------------------------- o modelo de um passo
    b2 = keras.Input(shape=(board_size, board_size, canais), name="board")
    e2 = keras.Input(shape=(d_extras,), name="extras")
    h2 = keras.Input(shape=(unidades_lstm,), name="h")
    c2 = keras.Input(shape=(unidades_lstm,), name="c")
    f = encoder([b2, e2])
    hn, cn = celula([f, h2, c2])
    lg, qe, qi = cabecas([f, hn])
    modelo = keras.Model([b2, e2, h2, c2], [lg, qe, qi, hn, cn],
                         name=nome or f"meme_{canonico}")
    return modelo, encoder, celula, cabecas


def build_rnd(board_size=10, canais=N_CHANNELS, dim=64, largura=128, nome="rnd"):
    """*Random Network Distillation* (Burda et al., 2019): `(alvo, preditor)`.

    O alvo nasce aleatório e **nunca** treina — é ele que define o que "já foi visto"
    significa. O preditor aprende a copiá-lo, e o erro de predição vira a novidade de longo
    prazo `α_t` do NGU (eqs. 11 e 13). O preditor é deliberadamente maior que o alvo: um
    preditor mais fraco erraria em toda parte e o sinal viraria ruído constante.
    """
    def _tronco(profundo):
        inp = keras.Input(shape=(board_size, board_size, canais), name="board")
        y = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
        y = layers.Conv2D(32, 3, padding="same", activation="relu")(y)
        y = layers.Flatten()(y)
        if profundo:
            y = layers.Dense(largura, activation="relu")(y)
            y = layers.Dense(largura, activation="relu")(y)
        y = layers.Dense(dim)(y)
        return keras.Model(inp, y)

    alvo = _tronco(False)
    alvo.trainable = False
    preditor = _tronco(True)
    alvo._name = f"{nome}_alvo"
    preditor._name = f"{nome}_preditor"
    return alvo, preditor


def build_predicao_de_acao(board_size=10, canais=N_CHANNELS, dim=DIM_AP_PADRAO,
                           largura=128, n_actions=N_ACTIONS, nome="ap"):
    """A rede de predição de ação do NGU: `(f, classificador)`.

    `f(x)` é o **embedding controlável** — treinado para que, de `f(x_t)` e `f(x_{t+1})`, se
    possa prever a ação que levou de um ao outro. O ponto é o que ele *joga fora*: o que a
    ação do agente não controla não ajuda a prever a ação, e some do embedding. A memória
    episódica que mede novidade sobre esse espaço deixa de contar como "estado novo" tudo o
    que muda sem o agente ter feito nada.

    O mesmo `f(x)` também entra nas features não-visuais da rede principal (Apêndice B.2).
    """
    inp = keras.Input(shape=(board_size, board_size, canais), name="board")
    y = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    y = layers.Conv2D(32, 3, padding="same", activation="relu")(y)
    y = layers.Flatten()(y)
    y = layers.Dense(largura, activation="relu")(y)
    y = layers.Dense(dim, name="embed")(y)
    f = keras.Model(inp, y, name=f"{nome}_f")

    e0 = keras.Input(shape=(dim,), name="e0")
    e1 = keras.Input(shape=(dim,), name="e1")
    h = layers.Concatenate()([e0, e1])
    h = layers.Dense(largura, activation="relu")(h)
    logits = layers.Dense(n_actions, name="acao")(h)
    return f, keras.Model([e0, e1], logits, name=f"{nome}_clf")
