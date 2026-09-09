"""SINGD: a inversa que nunca é calculada. E o ASINGD, que é só essa troca.

O risco desta implementação é o mesmo do `test_kfac.py` e do `test_ekfac.py` — uma
curvatura errada não levanta exceção, ela devolve um número plausível — mais um risco
próprio: **um SINGD que não converge para lugar nenhum ainda treina**. Os fatores `K` e `C`
começam valendo `λ^(-1/4) I`, e nessa inicialização o pré-condicionador é exatamente
`∇W/λ`: um passo de primeira ordem com o learning rate dividido pelo amortecimento. Uma
implementação que nunca saísse do ponto de partida passaria em qualquer teste de "roda e
treina", e a curva dela seria a de um A2C com região de confiança — sem que nada acusasse.

Por isso os testes daqui têm quatro camadas:

1. **O Teorema 1.** Com os traços desacoplados (`singd_mode="ikfac"`), a dinâmica no
   espaço de Lie tem que convergir para a inversa amortecida `(A + λI)⁻¹ ∇W (G + λI)⁻¹` —
   a mesma direção que o K-FAC obtém invertendo, aqui obtida sem inverter. É a afirmação
   central de Lin et al. (2024) e ela é conferida contra `np.linalg.solve`.
2. **A invariância de escala.** `(cA) ⊗ (G/c)` é a mesma aproximação de Kronecker. O modo
   `singd`, com os traços acoplados, tem que dar a mesma direção; o `ikfac`, que os
   desacopla, não tem — e é essa diferença que separa os dois modos.
3. **As estruturas.** `diag` e `tril` são projeções no espaço tangente, não aproximações
   independentes: a diagonal tem que coincidir com a densa quando `A` e `G` já são
   diagonais, e a triangular tem que continuar triangular depois de qualquer número de
   passos — se o produto vazar para cima da diagonal, a álgebra de Lie deixou de ser
   fechada e a estrutura vira só um corte.
4. **A troca única.** O ASINGD só pode diferir do ACKTR no pré-condicionador; qualquer
   outra divergência faz a comparação entre as três curvas de segunda ordem medir outra
   coisa.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import pytest
import tensorflow as tf
from keras import layers

from snakeai.agents import ACKTR, ACKTRConfig, ASINGD, ASINGDConfig
from snakeai.kfac import KFac, SINGD
from snakeai.plot import ORDEM_ALGORITMOS, cores_por_algoritmo, familia_de

DAMP = 1e-1


def denso(entrada=4, saida=3, bias=False):
    inp = keras.Input(shape=(entrada,))
    return keras.Model(inp, layers.Dense(saida, use_bias=bias, name="d")(inp))


def cfg(**kw):
    base = dict(net="resnet_tiny", num_envs=32, rollout=8,
                eval_every_steps=10 ** 9, log_every_steps=10 ** 9,
                salvar_gif=False, salvar_grafico=False)
    base.update(kw)
    return ASINGDConfig(**base)


def _lote(semente=0, n=200, din=4, dout=3):
    rng = np.random.default_rng(semente)
    return (tf.constant(rng.normal(size=(n, din)), tf.float32),
            tf.constant(rng.normal(size=(n, dout)), tf.float32))


def _grad(semente=7, din=4, dout=3):
    return tf.constant(np.random.default_rng(semente).normal(size=(din, dout)), tf.float32)


def _roda(modelo, a, g, passos, **kw):
    """`passos` atualizações no espaço de Lie sobre a **mesma** estatística.

    Com `ema=0` a base não se move, então o que sobra é a dinâmica dos fatores — que é
    exatamente o que estes testes medem. Num treino de verdade `A` e `G` andam junto.
    """
    kw.setdefault("damping", DAMP)
    kw.setdefault("ema", 0.0)
    s = SINGD(modelo, **kw)
    camada = modelo.get_layer("d")
    for _ in range(passos):
        s.acumula([(camada, a, None)], [g])
    return s


# ================================================== 1. o Teorema 1, medido
def test_before_any_statistics_the_direction_is_the_gradient_over_the_damping():
    """`K Kᵀ ⊗ C Cᵀ = (1/λ) I` no ponto de partida — e é isso que torna o teste seguinte
    necessário. Uma implementação que nunca saísse daqui treinaria como um primeira ordem
    com `lr/λ` e passaria em qualquer teste de convergência."""
    m = denso()
    g = _grad()
    d = SINGD(m, damping=1e-2).precondiciona([g])[0].numpy()
    np.testing.assert_allclose(d, g.numpy() / 1e-2, rtol=1e-5)


def test_the_inverse_free_dynamics_converges_to_the_damped_inverse():
    """**Teorema 1 de Lin et al. (2024)**, conferido contra `np.linalg.solve`.

    Com os traços desacoplados, `K Kᵀ → (A + λI)⁻¹` e `C Cᵀ → (G + λI)⁻¹` a cada
    iteração, a menos de `O(β₁²)`. A referência aqui é a inversa **explícita**, montada
    com a mesma convenção de amortecimento — e não o `KFac` deste repositório, que usa o
    Tikhonov fatorado com a divisão `π` do apêndice do K-FAC e por isso amortece os dois
    lados de forma diferente.
    """
    m = denso()
    a, g = _lote()
    s = _roda(m, a, g, 300, mode="ikfac", lr_cov=0.5, momentum_cov=0.0)

    A, G = s._A["d"].numpy(), s._G["d"].numpy()
    grad = _grad()
    ref = (np.linalg.solve(A + DAMP * np.eye(4), grad.numpy())
           @ np.linalg.inv(G + DAMP * np.eye(3)))
    obtida = s.precondiciona([grad])[0].numpy()
    rel = np.linalg.norm(obtida - ref) / np.linalg.norm(ref)
    assert rel < 1e-4, f"a dinâmica parou a {rel:.2%} da inversa amortecida"


def test_the_factors_really_are_the_inverse_and_not_the_covariance():
    """O mesmo, um nível abaixo: `K Kᵀ (A + λI) = I`. Uma transposta trocada ou um fator
    guardado no espaço da covariância em vez do da inversa passaria no teste de direção
    para matrizes quase simétricas, e não passa aqui."""
    m = denso()
    a, g = _lote()
    s = _roda(m, a, g, 300, mode="ikfac", lr_cov=0.5, momentum_cov=0.0)

    K, A = s._K["d"].numpy(), s._A["d"].numpy()
    residuo = np.linalg.norm(K @ K.T @ (A + DAMP * np.eye(4)) - np.eye(4))
    assert residuo < 1e-3, f"‖K Kᵀ (A + λI) − I‖ = {residuo:.3e}"


def test_no_inversion_no_cholesky_no_eigendecomposition_is_ever_called():
    """O nome do algoritmo é uma afirmação sobre o **código**, não sobre o resultado.

    Se um dia alguém "consertar" a convergência chamando `tf.linalg.inv`, o número
    continuaria certo e o algoritmo deixaria de ser o do paper — o argumento inteiro dele
    é o custo `O(d³)` e a instabilidade em precisão reduzida que a inversão traz.
    """
    m = denso()
    a, g = _lote()
    camada = m.get_layer("d")

    def proibido(*_a, **_kw):
        raise AssertionError("o SINGD chamou uma operação de inversão")

    s = SINGD(m, damping=DAMP, ema=0.0)
    with pytest.MonkeyPatch.context() as mp:
        for nome in ("inv", "cholesky", "cholesky_solve", "eigh", "eig", "solve", "svd",
                     "triangular_solve", "lu", "qr", "pinv"):
            mp.setattr(tf.linalg, nome, proibido, raising=False)
        for _ in range(5):
            s.acumula([(camada, a, None)], [g])
        d = s.precondiciona([_grad()])[0].numpy()
    assert np.isfinite(d).all()


# ============================================== 2. a invariância de escala
def test_the_coupled_traces_make_the_step_invariant_to_the_kronecker_scale():
    """`(cA) ⊗ (G/c) = A ⊗ G` — a mesma aproximação, escrita com outra escala.

    O K-FAC amortecido não é invariante a ela: `λI` some ao lado de `cA` e domina `G/c`.
    O SINGD acopla os traços justamente para fechar esse buraco, e o `ikfac` — que os
    desacopla — é o controle que mostra que o teste está medindo o acoplamento e não uma
    simetria qualquer da conta.
    """
    a, g = _lote()

    def direcao(modo, c):
        s = _roda(denso(), a * np.sqrt(c), g / np.sqrt(c), 300,
                  mode=modo, lr_cov=0.5, momentum_cov=0.0)
        return s.precondiciona([_grad()])[0].numpy()

    def variacao(modo):
        d1, d10 = direcao(modo, 1.0), direcao(modo, 10.0)
        return np.linalg.norm(d1 - d10) / np.linalg.norm(d1)

    invariante, controle = variacao("singd"), variacao("ikfac")
    assert invariante < 1e-3, f"o modo singd variou {invariante:.2%} com c=10"
    assert controle > 100 * invariante, (
        f"o controle desacoplado variou só {controle:.2%} — o teste não está medindo "
        "o acoplamento dos traços")


# ==================================================== 3. as estruturas
def test_the_diagonal_structure_costs_first_order_memory():
    """A promessa da tabela do §3 do `docs/SINGD.md`: `d_i + d_o` em vez de `d_i² + d_o²`.
    Se os fatores voltarem a ser matrizes, o gradiente natural volta a custar o quadrado —
    e o preset `ASINGDConfig.diagonal()` deixa de significar o que promete."""
    s = _roda(denso(), *_lote(), 50, structure="diag", lr_cov=0.2)
    assert s._K["d"].shape == (4,)
    assert s._C["d"].shape == (3,)


def test_the_diagonal_matches_the_dense_one_when_the_factors_are_diagonal():
    """A projeção `Π̂` não é uma aproximação diferente: é a **mesma** dinâmica restrita ao
    subespaço. Onde o subespaço contém a solução — `A` e `G` diagonais —, as duas
    estruturas têm que dar a mesma direção."""
    rng = np.random.default_rng(1)
    a = tf.constant(np.eye(4)[rng.integers(0, 4, size=400)] * 2.0, tf.float32)
    g = tf.constant(np.eye(3)[rng.integers(0, 3, size=400)] * 1.5, tf.float32)
    grad = _grad()

    d = {est: _roda(denso(), a, g, 200, structure=est, damping=1e-2,
                    lr_cov=0.2, momentum_cov=0.0).precondiciona([grad])[0].numpy()
         for est in ("diag", "dense")}
    rel = np.linalg.norm(d["diag"] - d["dense"]) / np.linalg.norm(d["dense"])
    assert rel < 1e-4, f"diagonal e densa divergiram em {rel:.2%}"


def test_the_lower_triangular_structure_stays_lower_triangular():
    """O argumento do paper para as estruturas esparsas é que a álgebra de Lie é **fechada**
    sob o produto: `K (I − step)` continua triangular. Se vazar para cima da diagonal, a
    estrutura virou um corte arbitrário aplicado depois da conta — e o custo de memória
    prometido deixa de valer."""
    s = _roda(denso(), *_lote(), 100, structure="tril", lr_cov=0.2)
    for f in (s._K["d"].numpy(), s._C["d"].numpy()):
        np.testing.assert_allclose(np.triu(f, 1), 0.0, atol=0.0)


def test_the_factors_survive_a_thousand_steps():
    """A estabilidade numérica é metade do título do paper. O passo é normalizado por
    `β / max(1, ‖m‖_∞)` exatamente para isto — mil atualizações sem `NaN`, sem `inf` e sem
    fator colapsando a zero."""
    s = _roda(denso(), *_lote(), 1000, lr_cov=0.5, momentum_cov=0.5)
    for f in (s._K["d"].numpy(), s._C["d"].numpy()):
        assert np.isfinite(f).all()
        assert np.linalg.norm(f) > 1e-6
    assert np.isfinite(s.precondiciona([_grad()])[0].numpy()).all()


@pytest.mark.parametrize("kw", [{"structure": "cheia"}, {"mode": "kfac"}])
def test_an_unknown_structure_or_mode_fails_loudly(kw):
    """Um nome errado tem que estourar na construção, e não virar silenciosamente a
    estrutura densa — a variante gravada em `runs/` diria `+diag` e a execução seria outra
    coisa."""
    with pytest.raises(ValueError):
        SINGD(denso(), **kw)


def test_the_summary_says_which_preconditioner_ran():
    r = _roda(denso(), *_lote(), 10, structure="diag", mode="ikfac").resumo()
    assert r["estrutura"] == "diag"
    assert r["modo"] == "ikfac"
    assert r["inversao_livre"] is True
    assert np.isfinite(r["norma_media_K"]) and np.isfinite(r["norma_media_C"])


# ======================================================== 4. a troca única
def test_asingd_is_acktr_with_one_method_replaced():
    """Se qualquer outra coisa divergir, a comparação ACKTR × ACEKTR × ASINGD deixa de
    medir o pré-condicionador — e nada quebra."""
    assert issubclass(ASINGD, ACKTR)
    assert ASINGD.collect is ACKTR.collect
    assert ASINGD.iterate is ACKTR.iterate
    assert ASINGD._forward_e_gradientes is ACKTR._forward_e_gradientes
    assert ASINGD._cria_precondicionador is not ACKTR._cria_precondicionador


def test_asingd_uses_the_inverse_free_preconditioner():
    ag = ASINGD(cfg())
    assert isinstance(ag.kfac, SINGD)
    so_do_acktr = set(ACKTRConfig.__dataclass_fields__)
    assert isinstance(ACKTR(ACKTRConfig(**{k: v for k, v in cfg().__dict__.items()
                                           if k in so_do_acktr})).kfac, KFac)
    assert not isinstance(ag.kfac, type(None))


def test_asingd_is_its_own_algorithm_in_the_arena():
    ag = ASINGD(cfg())
    assert ag.algo == "asingd"
    assert "asingd" in ORDEM_ALGORITMOS
    assert familia_de("asingd") == "política"
    cores = cores_por_algoritmo({"acktr", "acektr", "asingd"})
    assert len({cores["acktr"], cores["acektr"], cores["asingd"]}) == 3


def test_asingd_trains():
    ag = ASINGD(cfg())
    for _ in range(3):
        s = ag.iterate()
    for chave in ("pg", "vf", "ent", "kl", "lr", "singd_norma_k", "singd_norma_c"):
        assert np.isfinite(s[chave]), f"{chave} virou {s[chave]}"
    assert s["ent"] > 0
    assert s["singd_inversao_livre"] == 1.0


def test_the_measured_kl_respects_the_target():
    """A mesma exigência do ACKTR e do ACEKTR: o alvo sai de uma aproximação quadrática, e
    esta é a KL que de fato aconteceu. Trocar o pré-condicionador não pode afrouxar isso."""
    ag = ASINGD(cfg(kl_max=1e-3))
    for _ in range(5):
        s = ag.iterate()
        assert s["kl"] <= 3 * s["kl_alvo"], f"KL {s['kl']:.5f} contra alvo {s['kl_alvo']}"


def test_the_default_arm_carries_no_mark_and_every_deviation_does():
    """A regra do repositório: o padrão não ganha marca, quem desvia é quem aparece. As
    três sementes de `asingd/resnet_small` rodaram o default — densa, modo `singd`,
    `inv_every=1` —, e cada preset tem que produzir um nome diferente para não dividir a
    identidade `(algo, variant, seed)` com elas na arena."""
    assert ASINGD(cfg()).variant == "resnet_tiny"   # o tronco do teste; o do contrato é o resnet_small
    assert ASINGD(cfg(structure="diag")).variant == "resnet_tiny+diag"
    assert ASINGD(cfg(structure="tril")).variant == "resnet_tiny+tril"
    assert ASINGD(cfg(singd_mode="ikfac")).variant == "resnet_tiny+ikfac"
    assert ASINGD(cfg(inv_every=10)).variant == "resnet_tiny+inv10"


def test_the_presets_are_the_configs_they_promise():
    assert ASINGDConfig.diagonal().structure == "diag"
    assert ASINGDConfig.triangular().structure == "tril"
    assert ASINGDConfig.ikfac().singd_mode == "ikfac"
    assert ASINGDConfig().structure == "dense"
    assert ASINGDConfig().singd_mode == "singd"
    assert ASINGDConfig().inv_every == 1, "sem decomposição para amortizar, a base é fresca"


def test_the_calibrated_trust_region_comes_from_the_acektr_validation():
    """`kl_cal_debias=True` e `kl_fator_inicial=15` não são escolha nova: são o que as
    execuções do ACEKTR mediram (`docs/EKFAC.md` §5.1). Herdá-los é o que faz a diferença
    entre as três curvas ser o pré-condicionador."""
    c = ASINGDConfig()
    assert c.kl_cal_debias is True
    assert c.kl_fator_inicial == 15.0
    assert c.rollout == ACKTRConfig.rollout
    assert c.kl_max == ACKTRConfig.kl_max
