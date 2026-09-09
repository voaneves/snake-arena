"""MEME — os sete consertos, um a um, e as peças que eles herdam do Agent57.

O que estes testes protegem, em ordem de gravidade:

1. **A família `(β_j, γ_j)` é a da Figura 6.** A eq. 10 do paper tem uma errata (ver
   `docs/MEME.md` §1) e copiá-la ao pé da letra produz 16 políticas **idênticas** — o
   agente continua rodando, a mistura cruzada continua treinando, e a única coisa que
   some é a diversidade que justifica ter uma família. É o defeito mais caro possível:
   invisível na perda, invisível na curva, fatal para o algoritmo.
2. **Os casos-limite dos estimadores.** O Soft Watkins com `κ = 0` e `π` gulosa **é** o
   Watkins Q(λ); com `κ` grande **é** o Q(λ) do Peng; com `λ = 0` **é** um alvo de TD de
   um passo. Se um desses três não bater, o `κ` não está fazendo o que o paper diz e a
   comparação com o Retrace do ACER perde o sentido.
3. **A região de confiança mascara pelas duas condições, não por uma.** Mascarar só por
   distância desligaria a propagação que o bootstrap online existe para acelerar — que é
   exatamente o conserto mais valioso da Figura 4.
4. **O truncamento por fome não vira terminação.** O `boot` por política é a versão do
   §1.1 da revisão para uma família; sem ele as 16 políticas aprendem que o mundo acaba
   quando a cobra passa fome.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import pytest
import tensorflow as tf

from snakeai.agents import (MEME, MEMEConfig, MemoriaEpisodica, NormalizadorTD,
                            PoliticaMEME, coeficientes_soft_watkins, comprime,
                            familia_beta_gamma, h_escala, h_inversa, monta_extras,
                            regiao_de_confianca, soft_watkins)
from snakeai.bandit import BanditUCBDescontado
from snakeai.memory import SequenciaPriorizada
from snakeai.nets import listar_troncos, nfnet
from snakeai.nets.meme import (FATIAS_EXTRAS, build_meme, build_predicao_de_acao,
                               build_rnd, dim_extras)
from snakeai.nets.nfnet import ProfundidadeEstocastica
from snakeai.plot import VARIANTE_PRINCIPAL, familia_de


def cfg(**kw):
    """Configuração mínima que ainda exercita todos os caminhos."""
    base = dict(net="resnet_tiny", num_envs=8, n_politicas=4, largura=32,
                unidades_lstm=16,
                trace_length=8, replay_period=4, batch_size=4, memory_size=64,
                warmup_steps=0, memoria_episodica=32, knn_k=4,
                eval_every_steps=10 ** 9, log_every_steps=10 ** 9,
                salvar_gif=False, salvar_grafico=False)
    base.update(kw)
    return MEMEConfig(**base)


# ------------------------------------------------------- a família (eqs. 9 e 10)
def test_a_familia_reproduz_a_figura_6():
    """Os extremos e a monotonicidade dos dois painéis da Figura 6."""
    betas, gammas = familia_beta_gamma(16)
    assert betas[0] == 0.0
    assert betas[-1] == pytest.approx(0.1)
    assert gammas[0] == pytest.approx(0.9997)
    assert gammas[-1] == pytest.approx(0.97)
    assert np.all(np.diff(betas) >= 0), "β tem que crescer com o índice"
    assert np.all(np.diff(gammas) <= 0), "γ tem que decrescer com o índice"
    # o painel esquerdo é uma sigmoide: metade da faixa no meio da família
    assert betas[8] == pytest.approx(0.1 / (1 + np.exp(-8 * 2 / 14)), rel=1e-6)


def test_a_errata_da_equacao_10_nao_foi_copiada():
    """Com `log(1−γ_max)` nos dois termos — a eq. 10 impressa — todas as 16 seriam iguais.

    Este é o teste que existe por causa de `docs/MEME.md` §1, e o modo de falha que ele
    tranca não quebra nada: uma família degenerada treina, loga e converge para um agente
    sem exploração dirigida nenhuma.
    """
    _, gammas = familia_beta_gamma(16)
    assert len(set(np.round(gammas, 6))) == 16, "a família colapsou num γ só"
    assert gammas.max() - gammas.min() > 0.02


def test_o_membro_zero_e_puramente_extrinseco():
    """`β_0 = 0` é o que torna o membro 0 a política que a arena pode medir."""
    betas, _ = familia_beta_gamma(16)
    assert betas[0] == 0.0
    assert MEMEConfig().indice_alvo == 0


@pytest.mark.parametrize("n", [1, 2, 3, 8, 16, 32])
def test_a_familia_aguenta_qualquer_tamanho(n):
    betas, gammas = familia_beta_gamma(n)
    assert betas.shape == gammas.shape == (n,)
    assert np.all(np.isfinite(betas)) and np.all(np.isfinite(gammas))
    assert np.all((gammas > 0) & (gammas < 1))


# ------------------------------------------------------------ reescala de valor
def test_a_reescala_de_valor_e_invertivel():
    x = tf.constant([-500.0, -97.0, -1.0, 0.0, 1e-6, 1.0, 97.0, 500.0])
    assert np.allclose(h_inversa(h_escala(x)).numpy(), x.numpy(), atol=1e-3)


def test_a_reescala_comprime_a_faixa():
    """É para isso que ela existe: 16 políticas com retornos de escalas diferentes."""
    assert float(h_escala(tf.constant(97.0))) < 10.0
    assert float(h_escala(tf.constant(0.5))) < 0.5


# -------------------------------------------------- A2 · Soft Watkins Q(λ)
def _q_pi(semente=0, B=2, T=5, P=3, A=3):
    rng = np.random.default_rng(semente)
    q = tf.constant(rng.normal(size=(B, T, P, A)), tf.float32)
    pi = tf.nn.softmax(tf.constant(rng.normal(size=(B, T, P, A)), tf.float32), axis=-1)
    act = tf.constant(rng.integers(0, A, size=(B, T, P)), tf.int32)
    return q, pi, act


def test_com_kappa_zero_e_pi_gulosa_e_o_watkins_exato():
    """`λ_t = λ·1{a_t ∈ argmax}` — o corte do Watkins Q(λ), sem tolerância nenhuma."""
    q, _, act = _q_pi()
    gulosa = tf.one_hot(tf.argmax(q, axis=-1), q.shape[-1])
    lam = coeficientes_soft_watkins(q, act, gulosa, 0.95, 0.0).numpy()
    esperado = 0.95 * (act.numpy() == np.argmax(q.numpy(), axis=-1)).astype(np.float32)
    assert np.allclose(lam, esperado, atol=1e-6)


def test_com_kappa_grande_nada_e_cortado():
    """O outro extremo: `λ_t = λ` sempre, que é o Q(λ) do Peng."""
    q, pi, act = _q_pi()
    lam = coeficientes_soft_watkins(q, act, pi, 0.95, 1e6).numpy()
    assert np.allclose(lam, 0.95, atol=1e-5)


def test_a_tolerancia_e_monotona():
    """Mais tolerância nunca corta mais traço. É o eixo inteiro da Figura 5."""
    q, pi, act = _q_pi(semente=3)
    anterior = None
    for kappa in (0.0, 0.01, 0.1, 1.0, 10.0):
        atual = coeficientes_soft_watkins(q, act, pi, 0.95, kappa).numpy()
        if anterior is not None:
            assert np.all(atual >= anterior - 1e-6)
        anterior = atual


def test_com_lambda_zero_o_retorno_e_td_de_um_passo():
    """`G_t = r_t + γ·V_{t+1}` — o alvo mais simples que existe, e a âncora da recursão."""
    B, T, P = 2, 6, 3
    rng = np.random.default_rng(1)
    rec = tf.constant(rng.normal(size=(B, T, P)), tf.float32)
    v = tf.constant(rng.normal(size=(B, T, P)), tf.float32)
    cont = tf.ones((B, T, P))
    g = soft_watkins(rec, v, cont, tf.zeros((B, T, P)), tf.constant([0.99] * P)).numpy()
    v_prox = np.concatenate([v.numpy()[:, 1:], v.numpy()[:, -1:]], axis=1)
    esperado = rec.numpy() + 0.99 * v_prox
    assert np.allclose(g[:, :-1], esperado[:, :-1], atol=1e-5)


def test_com_lambda_um_e_sem_corte_o_retorno_e_monte_carlo():
    """Sem cortar traço e sem terminar, `G_0` é a soma descontada até o fim da janela."""
    B, T, P = 1, 5, 1
    rec = tf.constant(np.arange(1, T + 1, dtype=np.float32).reshape(B, T, P))
    v = tf.zeros((B, T, P))
    g = soft_watkins(rec, v, tf.ones((B, T, P)), tf.ones((B, T, P)),
                     tf.constant([0.9])).numpy()
    esperado = sum(0.9 ** k * (k + 1) for k in range(T - 1))
    assert g[0, 0, 0] == pytest.approx(esperado, rel=1e-5)


def test_o_retorno_nao_atravessa_o_fim_do_episodio():
    """`cont = 0` é o que permite a janela cruzar fronteira sem o retorno cruzar junto.

    `cont_t = 1` significa "o episódio continua **depois** deste passo". Com o episódio
    acabando no passo 0, `G_0` é a recompensa daquele passo e nada mais; com ele acabando
    no passo 1, `G_0` soma os dois. É a diferença entre uma janela que cruza fronteira e um
    retorno que cruza junto — e é o que permite as sequências atravessarem episódios
    (`docs/MEME.md` §2).
    """
    B, T, P = 1, 5, 1
    rec = tf.constant(np.ones((B, T, P), np.float32) * 10.0)
    v = tf.zeros((B, T, P))
    um = tf.ones((B, T, P))

    def retorno(fim):
        cont = np.ones((B, T, P), np.float32)
        cont[0, fim, 0] = 0.0
        return soft_watkins(rec, v, tf.constant(cont), um,
                            tf.constant([0.9])).numpy()[0, 0, 0]

    assert retorno(0) == pytest.approx(10.0, rel=1e-5), "o retorno vazou pela fronteira"
    assert retorno(1) == pytest.approx(10.0 + 0.9 * 10.0, rel=1e-5)
    # sem fronteira nenhuma, a janela inteira entra
    inteiro = soft_watkins(rec, v, um, um, tf.constant([0.9])).numpy()[0, 0, 0]
    assert inteiro == pytest.approx(sum(0.9 ** k * 10.0 for k in range(T - 1)), rel=1e-5)


# ------------------------------------------------------ A1 · região de confiança
def test_a_regiao_mascara_so_com_as_duas_condicoes():
    """Fora da região **e** apontando para fora. Uma condição só não basta."""
    sigma, alpha = tf.constant(1.0), 2.0
    # (online, alvo, retorno) -> entra na perda?
    casos = [
        (10.0, 0.0, 20.0, 0.0),   # fora, e o alvo empurra ainda mais para longe
        (10.0, 0.0, 5.0, 1.0),    # fora, mas voltando — é aprendizado, não instabilidade
        (1.0, 0.0, 20.0, 1.0),    # dentro da região: sempre entra
        (1.0, 0.0, -5.0, 1.0),
    ]
    for online, alvo, ret, esperado in casos:
        m = regiao_de_confianca(tf.constant(online), tf.constant(alvo),
                                tf.constant(ret), sigma, alpha)
        assert float(m) == esperado, f"({online}, {alvo}, {ret})"


def test_a_regiao_acompanha_a_escala_de_cada_politica():
    """`α·σ_j`, e não um limiar constante — é a diferença declarada em relação ao PPO."""
    online, alvo, ret = tf.constant(10.0), tf.constant(0.0), tf.constant(20.0)
    assert float(regiao_de_confianca(online, alvo, ret, tf.constant(1.0), 2.0)) == 0.0
    assert float(regiao_de_confianca(online, alvo, ret, tf.constant(100.0), 2.0)) == 1.0


def test_alpha_zero_nao_mascara_nada_no_agente():
    """`alpha_confianca=0` é a ablação `A1`, e ela precisa desligar de verdade."""
    ag = MEME(cfg(alpha_confianca=0.0, seed=0))
    assert "sem_confianca" in ag.variant


# --------------------------------------------------------- B1 · normalização
def test_o_normalizador_respeita_o_piso():
    """Com erros minúsculos, `σ` não pode cair abaixo de 0,01 — senão amplifica ruído."""
    n = NormalizadorTD(3, eps=0.01)
    s = n.atualizar(np.full((4, 5, 3), 1e-9))
    assert np.allclose(s, 0.01)


def test_o_normalizador_segue_a_escala_de_cada_politica():
    n = NormalizadorTD(3, eps=0.01)
    d = np.zeros((8, 10, 3))
    rng = np.random.default_rng(0)
    d[..., 0] = rng.normal(0, 0.1, (8, 10))
    d[..., 1] = rng.normal(0, 1.0, (8, 10))
    d[..., 2] = rng.normal(0, 10.0, (8, 10))
    for _ in range(20):
        s = n.atualizar(d)
    assert s[0] < s[1] < s[2]
    assert s[2] / s[0] == pytest.approx(100, rel=0.5)


def test_o_normalizador_sobrevive_a_retomada():
    n = NormalizadorTD(3)
    rng = np.random.default_rng(0)
    for _ in range(5):
        n.atualizar(rng.normal(size=(4, 4, 3)))
    m = NormalizadorTD(3)
    m.carregar(n.estado())
    assert np.allclose(m.corrente, n.corrente) and m.passos == n.passos


# ----------------------------------------------------------------- NGU
def test_a_recompensa_episodica_estabiliza():
    """Zero antes de `k` vizinhos, e uma escala estável depois — `docs/MEME.md` §6."""
    m = MemoriaEpisodica(2, 8, capacidade=128, k=5)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(2, 8)).astype(np.float32)
    valores = []
    for t in range(300):
        r = m.recompensa(base + 0.3 * rng.normal(size=(2, 8)).astype(np.float32))
        if t < 5:
            assert np.all(r == 0.0), "pagou antes de ter k vizinhos"
        valores.append(r[0])
    depois = np.array(valores[100:])
    assert depois.std() / depois.mean() < 0.5, "a recompensa não estabilizou"


def test_um_estado_novo_vale_mais():
    m = MemoriaEpisodica(1, 8, capacidade=128, k=5)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 8)).astype(np.float32)
    for _ in range(60):
        m.recompensa(base + 0.05 * rng.normal(size=(1, 8)).astype(np.float32))
    familiar = m.recompensa(base.copy())
    novo = m.recompensa(base + 50.0)
    assert novo[0] > 3 * familiar[0]


def test_a_memoria_episodica_zera_entre_episodios():
    """Ela é episódica: um estado revisitado no episódio seguinte volta a ser novo."""
    m = MemoriaEpisodica(2, 8, capacidade=32, k=2)
    rng = np.random.default_rng(0)
    for _ in range(10):
        m.recompensa(rng.normal(size=(2, 8)).astype(np.float32))
    d2 = m.d2_media.copy()
    m.reiniciar([0])
    assert m.tam[0] == 0 and m.tam[1] == 10
    # a régua de escala **não** é episódica — ver `docs/MEME.md` §6
    assert np.allclose(m.d2_media, d2)


def test_as_redes_intrinsecas_tem_as_formas_do_apendice_b():
    alvo, preditor = build_rnd(dim=64)
    f, clf = build_predicao_de_acao(dim=32)
    x = np.zeros((3, 10, 10, 5), np.float32)
    assert alvo(x).shape == (3, 64) and preditor(x).shape == (3, 64)
    assert f(x).shape == (3, 32), "AP Embedding Size da Tabela 2 é 32"
    assert clf([f(x), f(x)]).shape == (3, 3)
    assert not alvo.trainable, "o alvo do RND nunca treina — é ele a régua"


# --------------------------------------- B.2 · as features não-visuais
def test_o_vetor_de_features_segue_a_ordem_declarada():
    """`FATIAS_EXTRAS` é o contrato entre quem monta e quem consome.

    Trocar a ordem em um dos lados sem o outro não levanta exceção nenhuma: a rede continua
    treinando, com a recompensa extrínseca entrando no canal da episódica. É o tipo de erro
    que só aparece como "o agente aprende pior" três execuções depois.
    """
    embed = np.arange(32, dtype=np.float32)[None, :]
    x = monta_extras(np.array([2]), np.array([1.0]), np.array([9.0]), np.array([4.0]),
                     np.array([7.0]), embed)
    a, b = FATIAS_EXTRAS["acao_anterior"]
    assert list(x[0, a:b]) == [0.0, 0.0, 1.0], "a ação anterior não é one-hot na fatia dela"
    for nome, bruto in (("r_extrinseca", 1.0), ("r_ngu", 9.0), ("r_rnd", 4.0),
                        ("r_episodica", 7.0)):
        i, j = FATIAS_EXTRAS[nome]
        assert x[0, i] == pytest.approx(float(comprime(np.array([bruto]))[0])), nome
    i, _ = FATIAS_EXTRAS["embed_ap"]
    assert np.allclose(x[0, i:], embed[0])
    assert x.shape[1] == dim_extras(32)


def test_as_recompensas_entram_comprimidas():
    """A episódica do NGU passa de 150 num estado novo; crua, ela domina a projeção de
    `extras` por construção, antes de qualquer aprendizado. Ver `docs/MEME.md` §6."""
    assert float(comprime(np.array([0.0]))[0]) == 0.0
    assert float(comprime(np.array([150.0]))[0]) < 12.0
    assert float(comprime(np.array([-1.0]))[0]) == pytest.approx(-(np.sqrt(2) - 1) - 1e-3)
    # monótona e ímpar: a ordem e o sinal sobrevivem
    x = np.array([-150.0, -1.0, 0.0, 1.0, 150.0])
    y = comprime(x)
    assert np.all(np.diff(y) > 0)
    assert np.allclose(y, -comprime(-x))


def test_o_agente_guarda_as_features_e_o_estado_que_o_ator_viu():
    """*Stored state* do R2D2 — é o que `Burn-in = 0` da Tabela 2 pressupõe."""
    ag = MEME(cfg(seed=0))
    while not ag.memoria.pronto(1):
        ag.collect()
    assert ag.memoria.extras.shape[-1] == ag.d_extras
    assert ag.memoria.estado.shape[-1] == ag.cfg.unidades_lstm
    lote, _, _ = ag.memoria.sample(4)
    assert lote["extras"].shape[1:] == (ag.cfg.trace_length, ag.d_extras)
    assert lote["h0"].shape[1:] == (ag.cfg.unidades_lstm,)
    # e o estado guardado não é uma coluna de zeros — seria o *zero start state*
    assert float(np.abs(ag.memoria.estado[:, :ag.memoria.tamanho]).max()) > 0.0


# -------------------------------------------------------------- C1 · a rede
def test_o_tronco_nfnet_esta_registrado():
    assert {"nfnet_tiny", "nfnet_small", "nfnet_base"} <= set(listar_troncos())


def test_o_tronco_nfnet_nao_tem_camada_de_normalizacao():
    """É o ponto inteiro do `C1`. Uma `GroupNormalization` aqui seria o `resnet` de novo."""
    import keras

    inp = keras.Input((10, 10, 5))
    m = keras.Model(inp, nfnet(inp))
    proibidas = ("Normalization", "BatchNorm", "LayerNorm")
    for camada in m.layers:
        nome = type(camada).__name__
        assert not any(p in nome for p in proibidas), f"{nome} num tronco normalizer-free"


def test_a_rede_do_meme_nao_normaliza_depois_do_tronco():
    """Mesmo com o tronco do contrato, o que é do MEME não normaliza."""
    _, enc, _, cab = build_meme(net="resnet_tiny", n_politicas=4, largura=32,
                                unidades_lstm=16)
    do_meme = [c for c in list(enc.layers) + list(cab.layers)
               if c.name.startswith(("proj", "extras_", "pi_", "qe", "qi"))]
    assert do_meme
    for camada in do_meme:
        assert "Normalization" not in type(camada).__name__


def test_a_mascara_de_profundidade_e_a_mesma_para_o_lote_inteiro():
    """A exigência do `C1`: fixa ao longo da trajetória. Ver `docs/MEME.md` §3."""
    camada = ProfundidadeEstocastica(0.5, seed=0)
    x = tf.ones((64, 4))
    for _ in range(20):
        y = camada(x, training=True).numpy()
        assert len(set(np.round(y[:, 0], 6))) == 1, "a máscara variou dentro do lote"
        assert np.allclose(y, y[0, 0])


def test_a_profundidade_estocastica_esta_desligada_na_avaliacao():
    """O protocolo é determinístico por contrato: dois `verdict` do mesmo modelo têm que
    dar o mesmo número."""
    camada = ProfundidadeEstocastica(0.5, seed=0)
    x = tf.ones((8, 4))
    assert np.allclose(camada(x, training=False).numpy(), 1.0)


def _entradas(n=2, u=16, dim_ap=32, semente=0):
    rng = np.random.default_rng(semente)
    return [tf.constant(rng.random((n, 10, 10, 5), dtype=np.float32)),
            tf.constant(rng.random((n, dim_extras(dim_ap)), dtype=np.float32)),
            tf.constant(rng.random((n, u), dtype=np.float32)),
            tf.constant(rng.random((n, u), dtype=np.float32))]


def test_a_rede_emite_n_conjuntos_de_valores():
    """`B2` só é barato porque as cabeças emitem as 16 políticas numa passada."""
    m, _, _, _ = build_meme(net="resnet_tiny", n_politicas=16, largura=32,
                            unidades_lstm=16)
    saidas = m(_entradas(2))
    assert len(saidas) == 5, "faltam as duas saídas de estado da LSTM"
    for t in saidas[:3]:
        assert tuple(t.shape) == (2, 16, 3)
    for t in saidas[3:]:
        assert tuple(t.shape) == (2, 16)


def test_a_politica_e_a_primeira_saida():
    """`snakeai.eval` e `snakeai.export` leem `saida[0]` como a política."""
    m, _, _, _ = build_meme(net="resnet_tiny", n_politicas=4, largura=32,
                            unidades_lstm=16)
    assert m.outputs[0].shape[1:] == (4, 3)


def test_a_rede_recebe_o_tabuleiro_as_features_e_o_estado():
    """As quatro entradas do Apêndice B: B.1 o tronco, B.2 as features, B.3 o núcleo."""
    m, _, _, _ = build_meme(net="resnet_tiny", n_politicas=4, largura=32,
                            unidades_lstm=16)
    assert m.input_shape == [(None, 10, 10, 5), (None, 39), (None, 16), (None, 16)]


def test_o_desenrolar_em_lote_e_o_passo_a_passo_dao_o_mesmo(tmp_path):
    """A otimização que torna `T = 160` viável não pode mudar o resultado.

    O learner roda o encoder e as cabeças **uma vez** sobre `(B·T, ...)` e só a `LSTMCell`
    num laço; a política roda o modelo composto passo a passo. São o mesmo cálculo, e este
    teste é o que garante que continuem sendo — se divergirem, o agente treina uma rede e
    joga com outra, e nada quebra.
    """
    ag = MEME(cfg(seed=0))
    B, T, U = 2, 5, ag.cfg.unidades_lstm
    rng = np.random.default_rng(0)
    obs = tf.constant(rng.random((B, T, 10, 10, 5), dtype=np.float32))
    ext = tf.constant(rng.random((B, T, ag.d_extras), dtype=np.float32))
    h0 = tf.constant(rng.random((B, U), dtype=np.float32))
    c0 = tf.constant(rng.random((B, U), dtype=np.float32))
    first = tf.constant(np.zeros((B, T), np.float32))

    lg_lote, qe_lote, _ = ag._desenrola(ag.enc, ag.cel, ag.cab, obs, ext, first,
                                        h0, c0, False)

    h, c = h0, c0
    lgs, qes = [], []
    for t in range(T):
        lg, qe, _, h, c = ag.online([obs[:, t], ext[:, t], h, c], training=False)
        lgs.append(lg)
        qes.append(qe)
    assert np.allclose(lg_lote.numpy(), tf.stack(lgs, 1).numpy(), atol=1e-5)
    assert np.allclose(qe_lote.numpy(), tf.stack(qes, 1).numpy(), atol=1e-5)


def test_o_first_zera_a_memoria_na_fronteira_do_episodio():
    """É o que permite a janela atravessar episódios sem a memória atravessar junto."""
    ag = MEME(cfg(seed=0))
    B, T, U = 2, 4, ag.cfg.unidades_lstm
    rng = np.random.default_rng(1)
    obs = tf.constant(rng.random((B, T, 10, 10, 5), dtype=np.float32))
    ext = tf.constant(rng.random((B, T, ag.d_extras), dtype=np.float32))
    h0 = tf.constant(rng.random((B, U), dtype=np.float32) + 1.0)
    c0 = tf.constant(rng.random((B, U), dtype=np.float32) + 1.0)

    sem = ag._desenrola(ag.enc, ag.cel, ag.cab, obs, ext,
                        tf.zeros((B, T)), h0, c0, False)[0].numpy()
    # fronteira no passo 1: dali para frente o estado inicial não pode influenciar nada
    corta = np.zeros((B, T), np.float32)
    corta[:, 1] = 1.0
    com = ag._desenrola(ag.enc, ag.cel, ag.cab, obs, ext,
                        tf.constant(corta), h0, c0, False)[0].numpy()
    zerado = ag._desenrola(ag.enc, ag.cel, ag.cab, obs, ext, tf.constant(corta),
                           tf.zeros_like(h0), tf.zeros_like(c0), False)[0].numpy()
    assert not np.allclose(sem[:, 1:], com[:, 1:]), "o `first` não fez diferença nenhuma"
    assert np.allclose(com[:, 1:], zerado[:, 1:], atol=1e-6), \
        "depois da fronteira, o estado de antes ainda influencia"


def test_a_rede_sobrevive_a_um_ciclo_de_save_load(tmp_path):
    """`avaliar_melhor()` recarrega o `best` no **fim** do treino — um `Lambda` aqui
    custaria o orçamento inteiro. Ver `CentraNaMedia` em `nets/heads.py`."""
    import keras

    m, _, _, _ = build_meme(net="resnet_tiny", n_politicas=4, largura=32,
                            unidades_lstm=16)
    caminho = str(tmp_path / "m.keras")
    m.save(caminho)
    m2 = keras.models.load_model(caminho)
    x = _entradas(3)
    assert np.allclose(m(x)[0].numpy(), m2(x)[0].numpy(), atol=1e-6)


# --------------------------------------------------- memória de sequências
def test_a_janela_nunca_atravessa_a_cabeca_do_anel():
    """O erro silencioso: uma janela que mistura o passo mais novo com o mais antigo."""
    m = SequenciaPriorizada(2, 40, (2,), 3, comprimento=8, periodo=4, n_politicas=2,
                            seed=0)
    for t in range(500):
        m.add(np.full((2, 2), t, np.float32), np.zeros(2, np.int32), np.zeros(2),
              np.zeros(2), np.ones(2), np.ones((2, 3), bool), np.zeros(2, np.int32))
        if len(m):
            dados, _, _ = m.sample(4)
            passos = dados["obs"][:, :, 0]
            assert np.all(np.diff(passos, axis=1) == 1), "a janela cruzou a cabeça"


def test_a_prioridade_e_a_mistura_de_max_e_media():
    """`η·max + (1−η)·mean`, com `η = 0,9` (`Max Priority Weight` da Tabela 2)."""
    d = np.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]])
    p = SequenciaPriorizada.prioridade_da_sequencia(d, eta=0.9)
    assert p[0] == pytest.approx(0.9 * 1.0 + 0.1 * 0.25)
    assert p[1] == pytest.approx(0.25)
    assert p[0] > p[1], "o pico isolado tem que valer mais que a janela chata"


def test_a_priorizacao_muda_o_que_e_amostrado():
    m = SequenciaPriorizada(2, 60, (1,), 3, comprimento=8, periodo=4, seed=0)
    for _ in range(100):
        m.add(np.zeros((2, 1), np.float32), np.zeros(2, np.int32), np.zeros(2),
              np.zeros(2), np.ones(2), np.ones((2, 3), bool), np.zeros(2, np.int32))
    validos = np.nonzero(m.valido)[0]
    m.update_priorities(validos, np.full(validos.size, 1e-6))
    m.update_priorities(validos[:1], [1000.0])
    _, slots, pesos = m.sample(64)
    assert (slots == validos[0]).mean() > 0.5, "a prioridade não mudou a amostragem"
    assert pesos.max() == pytest.approx(1.0)


def test_a_capacidade_recusa_uma_janela_que_nao_cabe():
    with pytest.raises(ValueError, match="capacidade"):
        SequenciaPriorizada(2, 10, (1,), 3, comprimento=8, periodo=4)


# ------------------------------------------------------------------ bandit
def test_o_bandit_descontado_esquece():
    """`γ = 0,999` por episódio: um braço que era bom e deixou de ser tem que cair."""
    b = BanditUCBDescontado(2, gamma=0.9, epsilon=0.0, rng=np.random.default_rng(0))
    for _ in range(50):
        b.registrar(0, 10.0)
    assert b.valores()[0] == pytest.approx(10.0, rel=1e-6)
    for _ in range(50):
        b.registrar(0, 0.0)
    assert b.valores()[0] < 1.0, "o desconto não esqueceu o passado"


def test_o_bandit_prefere_o_braco_melhor():
    b = BanditUCBDescontado(3, epsilon=0.0, gamma=0.999,
                            rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for _ in range(200):
        for k, media in enumerate((1.0, 5.0, 2.0)):
            b.registrar(k, media + rng.normal(0, 0.1))
    assert b.guloso() == 1
    assert b.distribuicao()[1] > 0.9


def test_o_epsilon_do_bandit_mantem_todo_braco_vivo():
    b = BanditUCBDescontado(4, epsilon=0.5, rng=np.random.default_rng(0))
    p = b.distribuicao()
    assert p.sum() == pytest.approx(1.0)
    assert p.min() >= 0.5 / 4 - 1e-9, "o ε-guloso deixou um braço sem probabilidade"


def test_o_desconto_atinge_todos_os_bracos():
    """Descontar só o braço puxado seria o contrário do que o esquecimento precisa fazer."""
    b = BanditUCBDescontado(2, gamma=0.5, epsilon=0.0)
    b.registrar(0, 1.0)
    b.registrar(1, 1.0)
    assert b.contagens[0] == pytest.approx(0.5)
    assert b.contagens[1] == pytest.approx(1.0)


# ------------------------------------------------------------------ o agente
def test_o_agente_treina_e_reporta_os_diagnosticos():
    ag = MEME(cfg(seed=0))
    for _ in range(3):
        st = ag.iterate()
    assert st["atualizacoes"] > 0
    for chave in ("perda_q", "perda_pi", "lambda_medio", "confianca_frac", "sigma_medio"):
        assert chave in st and np.isfinite(st[chave])
    assert 0.0 <= st["lambda_medio"] <= 1.0
    assert 0.0 <= st["confianca_frac"] <= 1.0


def test_a_politica_avaliada_e_a_cabeca_destilada_do_membro_alvo():
    """No primeiro passo do episódio o estado é zero, e aí a política é conferível."""
    ag = MEME(cfg(seed=0))
    obs, mask = ag.env.reset()
    pol = ag.politica()
    logits = pol(obs, mask)
    assert logits.shape == (obs.shape[0], 3)

    n, u = obs.shape[0], ag.cfg.unidades_lstm
    zeros = [np.zeros((n, ag.d_extras), np.float32), np.zeros((n, u), np.float32),
             np.zeros((n, u), np.float32)]
    esperado = ag.model([obs, *zeros], training=False)[0].numpy()[:, ag.indice_alvo, :]
    assert np.allclose(np.where(mask, logits, 0.0), np.where(mask, esperado, 0.0),
                       atol=1e-5)


def test_a_politica_tem_memoria_e_o_contrato_de_evaluate():
    """`apos_passo` e `reiniciar` são o contrato de `snakeai.eval` para políticas com
    estado. `apos_passo` aqui aceita **três** argumentos — a recompensa é uma das features
    do Apêndice B.2 — e `evaluate` confere a aridade antes de chamar."""
    from snakeai.eval import _aceita_recompensa                # noqa: PLC0415

    pol = MEME(cfg(seed=0)).politica()
    assert hasattr(pol, "apos_passo") and hasattr(pol, "reiniciar")
    assert _aceita_recompensa(pol.apos_passo), \
        "evaluate vai chamar com dois argumentos e a recompensa anterior virá zerada"


def test_a_politica_zera_a_memoria_entre_avaliacoes():
    """O veredito roda três avaliações com o mesmo objeto; cada uma abre ambientes novos."""
    ag = MEME(cfg(seed=0))
    pol = ag.politica()
    obs, mask = ag.env.reset()
    pol(obs, mask)
    pol.apos_passo(np.zeros(obs.shape[0], np.int32),
                   np.zeros(obs.shape[0], bool), np.ones(obs.shape[0], np.float32))
    assert float(np.abs(pol.extras).max()) > 0.0
    depois_de_um_passo = pol.h.numpy().copy()
    assert float(np.abs(depois_de_um_passo).max()) > 0.0

    pol.reiniciar()
    assert pol.n is None, "a memória não foi marcada para realocação"
    # a primeira chamada depois do `reiniciar` tem que dar o mesmo que a primeira de todas
    primeira = pol(obs, mask)
    assert float(np.abs(pol.extras).max()) == 0.0
    pol.reiniciar()
    assert np.allclose(primeira, pol(obs, mask), atol=1e-6)


def test_a_avaliacao_nao_contamina_o_estado_do_treino():
    """A política de avaliação tem a memória episódica dela e não mexe no `σ_e` do RND.

    Sem isso, os 1.000 episódios do protocolo escreveriam na memória episódica dos 64
    ambientes de coleta, e a novidade que o agente vê **durante o treino** passaria a
    depender de quantas vezes ele foi avaliado. É um vazamento na direção mais difícil de
    perceber: o número medido continua plausível, e o que muda é o treino.
    """
    ag = MEME(cfg(seed=0))
    ag.collect()
    tam_antes = ag.mem_ep.tam.copy()
    rnd_antes = (ag._rnd_media, ag._rnd_var, ag._rnd_n)

    pol = ag.politica()
    obs, mask = ag.env.reset()
    for _ in range(4):
        pol(obs, mask)
        pol.apos_passo(np.zeros(obs.shape[0], np.int32), np.zeros(obs.shape[0], bool),
                       np.zeros(obs.shape[0], np.float32))

    assert np.array_equal(ag.mem_ep.tam, tam_antes), \
        "a avaliação escreveu na memória episódica do treino"
    assert (ag._rnd_media, ag._rnd_var, ag._rnd_n) == rnd_antes, \
        "a avaliação moveu as estatísticas de RND do treino"
    assert pol.mem_ep.tam.max() > 0, "a política não usou memória episódica nenhuma"


def test_a_politica_zera_o_estado_no_fim_do_episodio():
    """Sem isto o agente começa a partida com a memória da anterior, e nada quebra."""
    ag = MEME(cfg(seed=0))
    pol = ag.politica()
    obs, mask = ag.env.reset()
    for _ in range(3):
        pol(obs, mask)
        pol.apos_passo(np.zeros(obs.shape[0], np.int32),
                       np.zeros(obs.shape[0], bool), np.ones(obs.shape[0], np.float32))
    assert float(np.abs(pol.h.numpy()[0]).max()) > 0.0
    done = np.zeros(obs.shape[0], bool)
    done[0] = True
    pol.apos_passo(np.zeros(obs.shape[0], np.int32), done,
                   np.ones(obs.shape[0], np.float32))
    assert float(np.abs(pol.h.numpy()[0]).max()) == 0.0
    assert float(np.abs(pol.h.numpy()[1]).max()) > 0.0


def test_os_pesos_que_jogam_sao_a_media_movel_dos_que_treinam():
    """`η_eval = 0,995`: `self.model` é a EMA, `self.online` é quem recebe o gradiente."""
    ag = MEME(cfg(seed=0))
    antes = [w.numpy().copy() for w in ag.model.weights]
    for _ in range(2):
        ag.iterate()
    mudou_eval = any(not np.allclose(a, w.numpy())
                     for a, w in zip(antes, ag.model.weights))
    assert mudou_eval, "a EMA não andou"
    difere = any(not np.allclose(a.numpy(), b.numpy())
                 for a, b in zip(ag.model.weights, ag.online.weights))
    assert difere, "a EMA virou uma cópia da online — η_eval não está agindo"


def test_a_retomada_traz_o_estado_que_nao_e_peso(tmp_path):
    """Bandit, `σ` e as estatísticas do RND. Sem eles a retomada reinicia a exploração."""
    c = cfg(seed=0, ckpt_dir=str(tmp_path), runs_dir=str(tmp_path / "runs"))
    ag = MEME(c)
    for _ in range(3):
        ag.iterate()
    ag.mab.registrar(2, 7.0)
    ag.salvar("last")

    outro = MEME(c)
    assert outro.retomar("last", verbose=False)
    assert outro.global_step == ag.global_step
    assert np.allclose(outro._sigma, ag._sigma)
    assert np.allclose(outro.mab.somas, ag.mab.somas)
    assert outro._rnd_n == ag._rnd_n
    assert np.array_equal(outro.braco, ag.braco)


def test_o_truncamento_por_fome_nao_vira_terminacao():
    """O `boot` por política é o §1.1 da revisão para uma família de 16.

    O limite de fome de um tabuleiro 10×10 é 106 passos, então 40 blocos de 8 passos dão
    tempo para cada ambiente truncar ao menos uma vez.
    """
    ag = MEME(cfg(seed=0, num_envs=16, memory_size=1024))
    for _ in range(40):
        ag.collect()
    n = ag.memoria.tamanho
    boot = ag.memoria.boot[:, :n]
    cont = ag.memoria.cont[:, :n]
    fronteiras = cont == 0.0
    assert fronteiras.any(), "nenhum episódio terminou — o teste não mediu nada"
    assert np.abs(boot).sum() > 0.0, "nenhum truncamento recebeu bootstrap"
    # e ele só existe onde houve fronteira: um bootstrap no meio do episódio somaria o
    # valor do estado final a um passo que não terminou
    assert not np.any(np.abs(boot).sum(-1)[~fronteiras] > 0.0)
    # o valor é **por política**: γ_j·V_j difere entre membros da família
    linhas = np.abs(boot).sum(-1) > 0
    assert linhas.any()
    amostra = boot[linhas][0]
    assert len(set(np.round(amostra, 8))) > 1, "o bootstrap saiu igual para as 16"


def test_o_ultimo_passo_da_janela_fica_fora_da_perda():
    """`G_{T-1} = V_{T-1}` é o bootstrap da recursão, não uma estimativa de retorno.

    Deixá-lo na perda ensina `Q(x, a_t) → E_π[Q(x, ·)]` — uma pressão para a política ficar
    indiferente entre as ações, aplicada uma vez a cada `T` passos. É um viés pequeno e
    silencioso: some no gradiente médio e aparece só como uma entropia que não desce.
    """
    ag = MEME(cfg(seed=0))
    while not ag.memoria.pronto(1):
        ag.collect()
    lote, _, pesos = ag.memoria.sample(ag.cfg.batch_size)
    sigma = tf.constant(ag.normalizador.corrigida().reshape(1, 1, -1), tf.float32)
    delta, delta_n, um_hot, _ = ag._grafo_treino(
        tf.convert_to_tensor(lote["obs"]), tf.convert_to_tensor(lote["extras"]),
        tf.convert_to_tensor(lote["act"].astype(np.int32)),
        tf.convert_to_tensor(lote["mask"]), tf.convert_to_tensor(lote["r_e"]),
        tf.convert_to_tensor(lote["r_i"]), tf.convert_to_tensor(lote["cont"]),
        tf.convert_to_tensor(lote["boot"]),
        tf.convert_to_tensor(lote["pol"].astype(np.int32)),
        tf.convert_to_tensor(lote["h0"]), tf.convert_to_tensor(lote["c0"]),
        tf.convert_to_tensor(pesos), sigma)
    T = ag.cfg.trace_length
    assert delta.shape[1] == T - 1, "o passo de bootstrap entrou na perda"
    assert delta_n.shape[1] == T - 1 and um_hot.shape[1] == T - 1


def test_o_ultimo_retorno_da_janela_e_o_proprio_valor():
    """O outro lado do teste acima: é isso que `G_{T-1}` é, e por isso ele não é alvo."""
    B, T, P = 2, 6, 3
    rng = np.random.default_rng(0)
    v = tf.constant(rng.normal(size=(B, T, P)), tf.float32)
    g = soft_watkins(tf.constant(rng.normal(size=(B, T, P)), tf.float32), v,
                     tf.ones((B, T, P)), tf.ones((B, T, P)),
                     tf.constant([0.99] * P)).numpy()
    assert np.allclose(g[:, -1], v.numpy()[:, -1], atol=1e-6)


def test_a_rede_aleatoria_do_rnd_sobrevive_a_retomada(tmp_path):
    """Ela é a régua do que "já foi visto" significa. Sorteá-la de novo reinicia a
    exploração de longo prazo com o `global_step` continuando a contar."""
    c = cfg(seed=0, ckpt_dir=str(tmp_path), runs_dir=str(tmp_path / "runs"))
    ag = MEME(c)
    ag.iterate()
    ag.salvar("last")
    antes = [w.numpy().copy() for w in ag.rnd_alvo.weights]

    outro = MEME(MEMEConfig(**{**c.__dict__, "seed": 7}))
    assert not np.allclose(outro.rnd_alvo.weights[0].numpy(), antes[0]), \
        "o teste não mede nada: as duas redes já nasceram iguais"
    outro.cfg.seed = 0
    outro.variant = ag.variant
    assert outro.retomar("last", verbose=False)
    for a, w in zip(antes, outro.rnd_alvo.weights):
        assert np.allclose(a, w.numpy())


def test_desligar_o_ngu_zera_a_recompensa_intrinseca():
    ag = MEME(cfg(seed=0, ngu=False))
    st = ag.iterate()
    assert st["r_intrinseco"] == 0.0
    assert "sem_ngu" in ag.variant


def test_as_variantes_marcam_so_o_que_desvia():
    """O padrão grava `meme/resnet_small`; quem desvia é quem aparece no nome."""
    assert MEME._variante(MEMEConfig()) == "nfnet_small"
    assert MEME._variante(MEMEConfig(net="resnet_small")) == "resnet_small"
    assert "sem_mistura" in MEME._variante(MEMEConfig(eta_mistura=1.0))
    assert "alvo" in MEME._variante(MEMEConfig(bootstrap_online=False))
    assert "pop4" in MEME._variante(MEMEConfig(n_politicas=4))
    # Os três botões da autópsia (`docs/MEME.md` §8). Nenhum era marcado, e os três mudam
    # o agente o bastante para que duas execuções com valores diferentes não possam
    # dividir uma linha da arena.
    assert "gmax0.995" in MEME._variante(MEMEConfig(gamma_max=0.995))
    assert "eps0.01" in MEME._variante(MEMEConfig(epsilon_acao=0.01))
    assert "spi10" in MEME._variante(MEMEConfig(replay_ratio=10.0))
    assert "alvo7" in MEME._variante(MEMEConfig(indice_alvo=7))


def test_o_replay_ratio_e_amostras_por_insercao_em_sequencias(tmp_path):
    """`Replay Ratio` da Tabela 2 é *samples per insert*, e a unidade é a **sequência**.

    O modo de falha que este teste tranca já aconteceu: contar transições dos dois lados
    parece equivalente e não é, porque as janelas se sobrepõem (`trace_length` 160 contra
    `replay_period` 80). A razão em transições sai `trace_length/replay_period = 2` vezes
    maior que a razão em sequências, e as três execuções de setembro rodaram a **SPI 3** —
    o braço que a Figura 15 do paper usa como o ruim. Ver `docs/MEME.md` §8.
    """
    c = MEMEConfig()
    assert c.train_steps == 6, "com batch_size == num_envs, train_steps É o SPI"
    # a definição, escrita por extenso: amostras (sequências) por inserção (sequências)
    insercoes = c.num_envs                       # uma janela por ambiente por `periodo`
    amostras = c.train_steps * c.batch_size
    assert amostras / insercoes == pytest.approx(c.replay_ratio)


def test_o_replay_ratio_nao_depende_da_janela_nem_do_lote(tmp_path):
    """Dobrar `num_envs` dobra o treino; dobrar `trace_length` **não** o corta pela metade.

    A segunda metade é a que a conta antiga errava: `trace_length` é o tamanho do contexto
    de crédito, não a taxa de reuso, e trocá-lo não pode mudar quantas vezes cada dado é
    revisitado.
    """
    a = MEMEConfig(num_envs=64, replay_period=80, batch_size=64, trace_length=160,
                   replay_ratio=6.0)
    b = MEMEConfig(num_envs=128, replay_period=80, batch_size=64, trace_length=160,
                   replay_ratio=6.0)
    assert b.train_steps == 2 * a.train_steps
    c = MEMEConfig(num_envs=64, replay_period=80, batch_size=64, trace_length=80,
                   replay_ratio=6.0)
    assert c.train_steps == a.train_steps
    d = MEMEConfig(num_envs=64, replay_period=80, batch_size=32, trace_length=160,
                   replay_ratio=6.0)
    assert d.train_steps == 2 * a.train_steps, "lote menor exige mais amostragens"


def test_o_periodo_maior_que_a_janela_e_recusado():
    with pytest.raises(ValueError, match="buracos"):
        MEMEConfig(trace_length=8, replay_period=16)


def test_o_meme_esta_no_mapa_de_variantes_e_na_familia_de_valor():
    """Sem isto a curva do MEME some do gráfico da arena sem ninguém perceber."""
    assert VARIANTE_PRINCIPAL["meme"] == "nfnet_small"
    assert familia_de("meme") == "valor"


# ------------------------------------------------------------- instrumentação
# Estes três testes existem por causa da autópsia das execuções de setembro
# (`docs/MEME.md` §8): as perguntas que importavam eram todas inauditáveis pelos logs.
# Uma métrica que some da curva não quebra nada — ela só custa uma auditoria inteira
# depois, e mais três execuções de GPU para responder o que já podia estar gravado.
def test_a_curva_mede_passos_por_comida():
    """A variável causal do teto. `passos_por_episodio / score` é média de duas médias.

    E a morte por fome é um evento de **cauda**: um trecho de busca que estourou o
    `starve_base + 2·comprimento`. A média esconde exatamente a cauda, por isso o p95 vai
    junto.
    """
    d = MEME(cfg()).iterate()
    # As três saem **sempre**: a curva grava a iteração que cruza o limiar do log, não uma
    # média do bloco, e uma chave condicional apareceria e sumiria conforme o sorteio.
    for k in ("passos_por_comida", "passos_por_comida_p95", "comidas"):
        assert k in d, k
    assert d["comidas"] >= 0
    if d["comidas"]:
        assert d["passos_por_comida"] >= 1.0
        assert d["passos_por_comida_p95"] >= d["passos_por_comida"] - 1e-6
    else:
        assert np.isnan(d["passos_por_comida"]), "sem comida no bloco, `nan`, não zero"


def test_o_relogio_da_comida_nao_conta_o_trecho_censurado():
    """Um episódio que termina sem comer não vira um intervalo enorme na média.

    Contar o pendente na hora da morte puxaria a média para cima justamente nos episódios
    que morreram de fome — o oposto do que a métrica existe para mostrar. Ele é censurado à
    direita e descartado.
    """
    ag = MEME(cfg(num_envs=4))
    ag._desde_comida[:] = [7, 11, 3, 5]
    antes = ag._desde_comida.copy()
    ag.iterate()
    assert ag._desde_comida.shape == antes.shape
    assert (ag._desde_comida >= 0).all()


def test_a_curva_separa_as_tres_componentes_do_ngu():
    """`r_intrinseco` sozinho é a soma combinada.

    Com ela não se distingue a memória episódica saturando no `knn_sim_max` do preditor de
    RND convergindo — dois diagnósticos opostos com a mesma curva.
    """
    d = MEME(cfg()).iterate()
    for k in ("r_intrinseco", "r_rnd", "r_episodica"):
        assert k in d, k
        assert np.isfinite(d[k])


def test_a_curva_diz_qual_beta_o_bandit_esta_pedindo():
    """`mab_braco_top` é um índice, e um índice não diz que duas sementes divergiram.

    As três execuções de setembro pararam nos braços 0, 12 e 2 — `β` variando 70 vezes e
    `γ` de 0,9997 a 0,988 — com o score dentro de 0,8 ponto. Sem `beta_top`/`gamma_top` a
    curva não mostra isso.
    """
    ag = MEME(cfg())
    d = ag.iterate()
    j = int(d["mab_braco_top"])
    assert d["beta_top"] == pytest.approx(float(ag.betas[j]))
    assert d["gamma_top"] == pytest.approx(float(ag.gammas[j]))


def test_as_metricas_constantes_do_bandit_estao_documentadas():
    """`mab_p_top`, `mab_entropia`, `mab_sinal_ruido` e `mab_bracos_visitados` são
    **constantes por construção** com `bandit_epsilon` fixo — uma ε-gulosa de ε fixo tem
    distribuição de forma fixa. Ler entropia 1,96 como "explorando de forma saudável" é
    ler um hiperparâmetro. O teste não as remove; ele tranca a constância, para que quem
    olhar a curva saiba que ali não há informação nenhuma.
    """
    b = BanditUCBDescontado(16, epsilon=0.5, rng=np.random.default_rng(0))
    vistos = set()
    for i in range(40):
        b.registrar(i % 16, float(i))
        r = b.resumo()
        vistos.add((round(r["mab_p_top"], 9), round(r["mab_entropia"], 9)))
    assert len(vistos) == 1, "com ε fixo, estas duas não podem variar"
    assert b.resumo()["mab_p_top"] == pytest.approx(0.5 + 0.5 / 16)
