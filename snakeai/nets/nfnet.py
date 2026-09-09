"""Tronco **sem camadas de normalização** — a NFNet do `C1` do MEME.

Por que isto existe
-------------------
Todo tronco deste repositório normaliza: `resnet.py` usa `GroupNormalization` e explica por
quê (as estatísticas de lote do PPO não sobrevivem ao rollout). O MEME (Kapturowski et al.,
2022, `C1`) mediu o contrário no cenário dele — *"several commonly used normalization layers
are in fact detrimental to performance in our setting"* — e trocou o tronco por uma variante
da NFNet (Brock et al., 2021), que atinge o mesmo efeito **sem normalizar nada**, com três
peças que se substituem uma à outra:

1. **Padronização escalada de pesos** (Qiao et al., 2019). Em vez de normalizar as
   *ativações* depois, normaliza-se o *kernel* antes:
   `Ŵ = γ_act · g · (W − μ_W) / (σ_W · √fan_in)`. A média e o desvio são por unidade de
   saída, `g` é um ganho aprendido e `γ_act` é a constante que compensa o encolhimento de
   variância da ativação (para ReLU, `√(2/(1−1/π)) ≈ 1,7139`). O efeito sobre a variância é
   o da normalização; o custo em tempo de inferência é zero, porque o kernel padronizado
   pode ser dobrado nos pesos.

2. **Escalonamento analítico de variância.** O bloco residual entra com `x/β_ℓ`, onde
   `β_ℓ = √(Var_ℓ)` é a variância *prevista* na entrada daquele bloco, e sai com o ramo
   multiplicado por `α`, de modo que `Var_{ℓ+1} = Var_ℓ + α²`. A variância cresce de forma
   conhecida em vez de ser medida — que é exatamente o que a normalização fazia.

3. **SkipInit** (o ganho do ramo residual nasce em zero): a rede começa sendo o *stem* puro
   e cresce a profundidade útil durante o treino.

Mais a **profundidade estocástica** (Huang et al., 2016) que o `C1` mantém, e o bloco
*Squeeze-Excite* que o Apêndice B.1 pede.

O que foi adaptado ao tabuleiro
-------------------------------
O paper descreve um *stem* de uma convolução 7×7 com passo 4 e seções com passos
`(1, 2, 2, 2)` — dimensionado para os 210×160 do Atari. Num tabuleiro 10×10 isso deixaria um
mapa 1×1 antes do primeiro bloco residual. Aqui o *stem* é 3×3 com passo 1 e **não há
redução espacial nenhuma**, que é a mesma decisão que `resnet.py` já tomou e documenta: com
`padding="same"` o campo receptivo cobre o tabuleiro depois de ~5 camadas, e jogar fora a
posição é o erro que afundava as redes com pooling do repositório antigo. Ver `docs/MEME.md`
§3.

Este tronco é **opcional**: `MEMEConfig.net` aceita `nfnet_small` e o nome entra na variante
da execução, então a curva com `C1` completo e a curva do tronco do contrato nunca se
misturam na arena.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers, ops

__all__ = ["PRESETS_NF", "TRONCOS_NF", "ConvPadronizada", "DensaPadronizada",
           "ProfundidadeEstocastica", "EscalaResidual", "GAMMA_RELU",
           "bloco_nf", "squeeze_excite", "nfnet"]

#: `γ` da ReLU: o fator que devolve variância unitária depois da ativação, `√(2/(1−1/π))`.
#: Sai da Tabela 1 do NFNet e é o que substitui o `scale` aprendido da normalização.
GAMMA_RELU = 1.7139588594436646


def _padroniza(kernel, ganho, eixos, fan_in, eps=1e-4):
    """`γ·g·(W − μ)/(σ·√fan_in)`, com `μ` e `σ` por unidade de saída."""
    media = ops.mean(kernel, axis=eixos, keepdims=True)
    var = ops.var(kernel, axis=eixos, keepdims=True)
    escala = ops.rsqrt(ops.maximum(var * fan_in, eps))
    return (kernel - media) * escala * ganho


@keras.saving.register_keras_serializable(package="snakeai")
class ConvPadronizada(layers.Layer):
    """Convolução 2D com padronização escalada de pesos. Sem normalização depois.

    O ganho `g` é aprendido, um por filtro, e nasce em 1 — é o único grau de liberdade de
    escala que sobra quando não há `BatchNorm` para reescalar as ativações.
    """

    def __init__(self, filtros, kernel=3, strides=1, padding="same", use_bias=True,
                 gamma=GAMMA_RELU, **kw):
        super().__init__(**kw)
        self.filtros = int(filtros)
        self.kernel_size = int(kernel)
        self.strides = int(strides)
        self.padding = padding
        self.use_bias = bool(use_bias)
        self.gamma = float(gamma)

    def build(self, forma):
        c = int(forma[-1])
        k = self.kernel_size
        self.kernel = self.add_weight(
            shape=(k, k, c, self.filtros), name="kernel",
            initializer=keras.initializers.VarianceScaling(scale=1.0, mode="fan_in",
                                                           distribution="untruncated_normal"))
        self.ganho = self.add_weight(shape=(1, 1, 1, self.filtros), name="ganho",
                                     initializer="ones")
        self.bias = (self.add_weight(shape=(self.filtros,), name="bias",
                                     initializer="zeros") if self.use_bias else None)
        self.fan_in = float(k * k * c)
        super().build(forma)

    def call(self, x):
        w = _padroniza(self.kernel, self.ganho * self.gamma, (0, 1, 2), self.fan_in)
        y = ops.conv(x, w, strides=self.strides, padding=self.padding)
        return y + self.bias if self.use_bias else y

    def compute_output_shape(self, forma):
        b, h, w = forma[0], forma[1], forma[2]
        if self.padding == "same":
            h = None if h is None else -(-h // self.strides)
            w = None if w is None else -(-w // self.strides)
        else:
            h = None if h is None else -(-(h - self.kernel_size + 1) // self.strides)
            w = None if w is None else -(-(w - self.kernel_size + 1) // self.strides)
        return (b, h, w, self.filtros)

    def get_config(self):
        return {**super().get_config(), "filtros": self.filtros,
                "kernel": self.kernel_size, "strides": self.strides,
                "padding": self.padding, "use_bias": self.use_bias, "gamma": self.gamma}


@keras.saving.register_keras_serializable(package="snakeai")
class DensaPadronizada(layers.Layer):
    """A `Dense` correspondente. É ela que as cabeças do MEME usam."""

    def __init__(self, unidades, ativacao=None, use_bias=True, gamma=GAMMA_RELU, **kw):
        super().__init__(**kw)
        self.unidades = int(unidades)
        self.ativacao = keras.activations.get(ativacao)
        self.nome_ativacao = keras.activations.serialize(self.ativacao)
        self.use_bias = bool(use_bias)
        self.gamma = float(gamma)

    def build(self, forma):
        c = int(forma[-1])
        self.kernel = self.add_weight(
            shape=(c, self.unidades), name="kernel",
            initializer=keras.initializers.VarianceScaling(scale=1.0, mode="fan_in",
                                                           distribution="untruncated_normal"))
        self.ganho = self.add_weight(shape=(1, self.unidades), name="ganho",
                                     initializer="ones")
        self.bias = (self.add_weight(shape=(self.unidades,), name="bias",
                                     initializer="zeros") if self.use_bias else None)
        self.fan_in = float(c)
        super().build(forma)

    def call(self, x):
        w = _padroniza(self.kernel, self.ganho * self.gamma, (0,), self.fan_in)
        y = ops.matmul(x, w)
        if self.use_bias:
            y = y + self.bias
        return self.ativacao(y) if self.ativacao is not None else y

    def compute_output_shape(self, forma):
        return (*forma[:-1], self.unidades)

    def get_config(self):
        return {**super().get_config(), "unidades": self.unidades,
                "ativacao": self.nome_ativacao, "use_bias": self.use_bias,
                "gamma": self.gamma}


@keras.saving.register_keras_serializable(package="snakeai")
class ProfundidadeEstocastica(layers.Layer):
    """Profundidade estocástica com máscara **única para o lote inteiro**.

    A máscara não é por amostra, e a diferença é o ponto do `C1`: *"resampling of the
    stochastic depth mask at each timestep injects additional noise into the bootstrap
    values, resulting in a higher-variance return estimator. As such, we employ a
    temporally-consistent stochastic depth mask which remains fixed over the length of each
    training trajectory."*

    Aqui uma atualização de gradiente processa um lote de sequências **achatado** em
    `(lote·T, ...)`: uma máscara por amostra sortearia um membro do conjunto diferente a
    cada passo de tempo, que é exatamente o que o paper proíbe. Uma máscara por lote é fixa
    ao longo de cada trajetória — a exigência do paper — e é o que cabe num modelo de
    entrada única, que é o que o exportador e a régua de avaliação deste repositório
    assumem. O preço é que todas as sequências do lote veem o mesmo membro do conjunto;
    o paper permitiria uma por sequência. Ver `docs/MEME.md` §3.

    Desligada fora do treino, sempre: o protocolo de avaliação é determinístico, e um
    modelo que sorteasse profundidade daria um número diferente a cada medição. O paper
    considerou e **descartou** fixar a máscara na hora de agir (Apêndice H.2).
    """

    def __init__(self, taxa=0.25, seed=None, **kw):
        super().__init__(**kw)
        self.taxa = float(taxa)
        self.seed = seed
        self.gerador = keras.random.SeedGenerator(seed)

    def call(self, x, training=None):
        if not training or self.taxa <= 0.0:
            return x
        manter = 1.0 - self.taxa
        forma = [1] * len(x.shape)
        u = keras.random.uniform(forma, seed=self.gerador, dtype=x.dtype)
        return x * ops.cast(u < manter, x.dtype) / manter

    def compute_output_shape(self, forma):
        return forma

    def get_config(self):
        return {**super().get_config(), "taxa": self.taxa, "seed": self.seed}


@keras.saving.register_keras_serializable(package="snakeai")
class EscalaResidual(layers.Layer):
    """`α·g·x` com `g` escalar aprendido nascendo em **zero** — o SkipInit da NFNet.

    Com `g = 0` a rede no passo 1 é o *stem* seguido de identidades: profundidade efetiva 1,
    que é o regime em que uma rede sem normalização de fato treina. O `α` é o passo com que
    a variância prevista cresce, `Var_{ℓ+1} = Var_ℓ + α²`, e mora aqui porque é o mesmo
    multiplicador.
    """

    def __init__(self, alpha=0.2, **kw):
        super().__init__(**kw)
        self.alpha = float(alpha)

    def build(self, forma):
        self.ganho = self.add_weight(shape=(), name="ganho", initializer="zeros")
        super().build(forma)

    def call(self, x):
        return x * (self.ganho * self.alpha)

    def compute_output_shape(self, forma):
        return forma

    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha}


def squeeze_excite(x, canais, razao=4, nome="se"):
    """Squeeze-Excite (Apêndice B.1), com o fator 2 da NFNet no lugar do 1 do SENet."""
    s = layers.GlobalAveragePooling2D(name=f"{nome}_gap")(x)
    s = DensaPadronizada(max(1, canais // razao), ativacao="relu", name=f"{nome}_d1")(s)
    s = DensaPadronizada(canais, ativacao="sigmoid", gamma=1.0, name=f"{nome}_d2")(s)
    s = layers.Rescaling(2.0, name=f"{nome}_x2")(s)
    s = layers.Reshape((1, 1, canais), name=f"{nome}_r")(s)
    return layers.Multiply(name=f"{nome}_mul")([x, s])


def bloco_nf(x, canais, beta, alpha, taxa_drop, nome, transicao=False):
    """Um bloco residual sem normalização. Devolve `(saida, beta_seguinte)`.

    `beta` é `√Var` prevista na entrada; a entrada é dividida por ele antes da ativação, e
    a variância na saída passa a ser `Var + α²` — o escalonamento analítico que substitui a
    normalização.
    """
    y = layers.Rescaling(1.0 / beta, name=f"{nome}_beta")(x)
    y = layers.Activation("relu", name=f"{nome}_a0")(y)
    atalho = (ConvPadronizada(canais, 1, gamma=1.0, name=f"{nome}_proj")(y)
              if transicao else x)
    y = ConvPadronizada(canais, 3, name=f"{nome}_c1")(y)
    y = layers.Activation("relu", name=f"{nome}_a1")(y)
    y = ConvPadronizada(canais, 3, name=f"{nome}_c2")(y)
    y = squeeze_excite(y, canais, nome=f"{nome}_se")
    y = EscalaResidual(alpha, name=f"{nome}_skipinit")(y)
    y = ProfundidadeEstocastica(taxa_drop, name=f"{nome}_drop")(y)
    saida = layers.Add(name=f"{nome}_add")([atalho, y])
    return saida, (beta ** 2 + alpha ** 2) ** 0.5


#: nome -> (blocos por seção, canais por seção). Sem passos: ver a nota sobre o tabuleiro
#: no docstring do módulo. Os tamanhos espelham os `PRESETS` residuais para que a
#: comparação `nfnet_small × resnet_small` seja de **normalização**, não de capacidade.
PRESETS_NF = {
    "nfnet_tiny": ((1, 1), (32, 32)),
    "nfnet_small": ((1, 1, 1), (48, 48, 48)),
    "nfnet_base": ((1, 1, 1, 1), (64, 64, 64, 64)),
}


def nfnet(x, preset="nfnet_small", taxa_drop=0.25, alpha=0.2, nome=None):
    """Tronco NFNet. Devolve o mapa `(B, B, canais)`, sem achatar — como o `resnet`."""
    if preset not in PRESETS_NF:
        raise ValueError(f"preset desconhecido: {preset!r}. Use um de {list(PRESETS_NF)}")
    blocos, canais = PRESETS_NF[preset]
    nome = nome or preset

    x = ConvPadronizada(canais[0], 3, name=f"{nome}_stem")(x)
    beta = 1.0
    anterior = canais[0]
    for s, (n_bl, c) in enumerate(zip(blocos, canais)):
        for i in range(n_bl):
            x, beta = bloco_nf(x, c, beta, alpha, taxa_drop, f"{nome}_s{s}b{i}",
                               transicao=(i == 0 and c != anterior))
            anterior = c
    return layers.Activation("relu", name=f"{nome}_saida")(x)


TRONCOS_NF = {
    nome: (lambda x, _p=nome: nfnet(x, preset=_p)) for nome in PRESETS_NF
}
