"""DreamerV3 — o modelo do mundo, as transformações, e a avaliação com memória.

Um agente baseado em modelo tem uma classe de falha que os outros não têm: o sonho pode
divergir do jogo sem que nada quebre. O ator então aprende uma política ótima para um mundo
que não existe, a curva fica achatada, e a conclusão errada ("modelo do mundo não funciona
neste ambiente") parece medida. Os testes daqui atacam essa classe: cada peça é conferida
contra a forma fechada, e a avaliação é conferida contra o esquecimento do latente.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import pytest
import tensorflow as tf

from snakeai.agents import DreamerV3, DreamerV3Config
from snakeai.agents.dreamerv3 import PoliticaRecorrente, _percentil
from snakeai.memory.sequencia import SequenceBuffer
from snakeai.env.vec_snake import N_ACTIONS, N_CHANNELS
from snakeai.nets.dreamer import (CANAIS_BINARIOS, PRESETS_DREAMER, CelulaRecorrente,
                                  amostra_straight_through, bins_simetricos,
                                  build_cabecas, build_decoder, build_encoder,
                                  de_two_hot, erro_de_reconstrucao, symexp, symlog,
                                  two_hot, unimix, unimix_acoes)
from snakeai.plot import ORDEM_ALGORITMOS, familia_de


def cfg(**kw):
    base = dict(preset="dreamer_tiny", num_envs=8, batch_size=4, seq_len=8,
                memory_size=200, warmup_steps=0, horizonte=5, collect_steps=8,
                eval_every_steps=10 ** 9, log_every_steps=10 ** 9,
                salvar_gif=False, salvar_grafico=False)
    base.update(kw)
    return DreamerV3Config(**base)


# --------------------------------------------- a verossimilhança da reconstrução
#
# Estes quatro testes trancam o defeito que cegou o modelo do mundo por completo, e que
# nenhum teste anterior pegava porque a perda *caía* — ela só caía até o valor de prever
# zero. O diagnóstico está em `snakeai/nets/dreamer.erro_de_reconstrucao` e os números
# brutos em `docs/diag_latente.json` e `docs/diag_verossimilhanca.json`.

def _obs_de_teste(comida_em=(3, 7)):
    """Uma observação do formato do contrato: canais binários com quase nada aceso."""
    o = np.zeros((1, 10, 10, N_CHANNELS), np.float32)
    o[0, 5, 5, 0] = 1.0                                   # corpo
    o[0, 5, 4, 1] = 1.0                                   # cabeça
    o[0, 5, 5, 2] = 1.0                                   # decaimento da cauda
    o[0, comida_em[0], comida_em[1], 3] = 1.0             # comida
    o[0, :, :, 4] = 0.03                                  # plano de comprimento
    return tf.convert_to_tensor(o)


def _saida_perfeita(obs, logit=12.0):
    """O que um decoder que aprendeu emitiria: **logit** nos binários, `symlog` nos contínuos.

    Montar isto à mão é o teste do contrato de tipo — passar logit onde se espera valor (ou
    o contrário) não levanta erro nenhum, só produz um número errado.
    """
    saida = symlog(obs).numpy()
    for c in CANAIS_BINARIOS:
        saida[..., c] = np.where(obs.numpy()[..., c] > 0.5, logit, -logit)
    return tf.convert_to_tensor(saida)


def test_squared_error_barely_punishes_a_blank_food_channel():
    """O custo de *não saber* onde está a comida, sob erro quadrático: 0,48.

    Contra `0,5·kl_dyn + 0,1·kl_rep = 0,6` que os termos de KL cobram só por guardar algo
    no latente. Guardar a comida não se pagava, e o latente ficava com 1,07 nats quando
    localizar uma célula entre cem exige `ln 100 = 4,6`.
    """
    obs = _obs_de_teste()
    branco = tf.zeros_like(obs)
    custo = float(tf.reduce_sum(tf.square(branco - symlog(obs))[..., 3]))
    assert custo == pytest.approx(float(symlog(tf.constant(1.0))) ** 2, rel=1e-5)
    assert custo < 0.5


def test_bernoulli_punishes_a_blank_food_channel_by_orders_of_magnitude_more():
    """A mesma ignorância, sob a lei certa. É esta diferença que move o argmax de 1,2%
    para 78% — com peso 1,0 e nada ajustado."""
    obs = _obs_de_teste()
    err_branco = float(tf.reduce_sum(erro_de_reconstrucao(tf.zeros_like(obs), obs)))
    err_bom = float(tf.reduce_sum(erro_de_reconstrucao(_saida_perfeita(obs), obs)))
    assert err_branco > 20 * err_bom
    # e em termos absolutos: ignorar a comida custa dezenas de nats, não 0,48
    assert err_branco > 30.0


def test_reconstruction_uses_logits_on_binary_channels_and_symlog_on_the_rest():
    """Contrato de tipo, porque errar isto é silencioso: nos três canais binários a saída do
    decoder é **logit**, nos dois contínuos é valor em `symlog`. Passar logit onde se espera
    valor não levanta erro, só produz número errado.
    """
    obs = _obs_de_teste()
    assert float(tf.reduce_sum(erro_de_reconstrucao(_saida_perfeita(obs, logit=30.0), obs))) < 1e-3

    # trocar as duas leis de lugar tem que piorar, e muito: `symlog(1) = 0,69` como logit
    # é uma probabilidade de 0,67, e `12` como valor em `symlog` é um número absurdo
    trocado = tf.where(
        tf.constant([c in CANAIS_BINARIOS for c in range(N_CHANNELS)]),
        symlog(obs), tf.where(obs > 0.5, 12.0, -12.0))
    assert float(tf.reduce_sum(erro_de_reconstrucao(trocado, obs))) > 100.0


def test_bins_resolution_keeps_a_one_bin_error_from_becoming_a_factor_of_e():
    """41 bins em ±20 dão espaçamento de **1 nat**, e como a saída volta por `symexp`, errar
    um bin virava um fator `e` = 2,7× na recompensa. Com 255 o mesmo erro vale ~17%."""
    b41, b255 = bins_simetricos(41).numpy(), bins_simetricos(255).numpy()
    assert np.exp(b41[1] - b41[0]) == pytest.approx(np.e, rel=1e-4)
    assert np.exp(b255[1] - b255[0]) < 1.2
    assert DreamerV3Config().n_bins == 255


# ------------------------------------------------------------------- symlog
def test_symlog_roundtrips():
    x = tf.constant([-1e6, -50.0, -1.0, 0.0, 0.3, 1.0, 97.0, 1e6])
    np.testing.assert_allclose(symexp(symlog(x)).numpy(), x.numpy(), rtol=1e-4)


def test_symlog_compresses_the_range_that_matters_here():
    """O retorno em Snake vai de ~0 a ~50 durante o treino. `symlog` põe os dois regimes
    na mesma ordem de grandeza, que é o que dispensa reajustar o learning rate."""
    assert float(symlog(tf.constant(50.0))) / float(symlog(tf.constant(1.0))) < 6.0


# ------------------------------------------------------------------ two-hot
def test_two_hot_is_a_distribution():
    bins = bins_simetricos(41)
    t = two_hot(tf.constant([-3.7, 0.0, 2.4, 19.9]), bins)
    np.testing.assert_allclose(tf.reduce_sum(t, axis=-1).numpy(), 1.0, atol=1e-5)
    assert int(tf.reduce_sum(tf.cast(t > 0, tf.int32))) <= 8, "no máximo dois bins por valor"


def test_two_hot_recovers_the_value():
    """A ida e a volta têm que ser exatas; senão a recompensa prevista vem enviesada."""
    bins = bins_simetricos(41)
    x = tf.constant([-11.3, -1.0, 0.0, 0.5, 7.7, 15.2])
    logits = tf.math.log(two_hot(x, bins) + 1e-12)
    np.testing.assert_allclose(de_two_hot(logits, bins).numpy(), x.numpy(), atol=1e-3)


def test_two_hot_on_a_bin_is_one_hot():
    bins = bins_simetricos(41)
    t = two_hot(tf.gather(bins, [7, 20, 33]), bins).numpy()
    assert (t.max(axis=-1) > 0.999).all()


def test_two_hot_clips_instead_of_wrapping():
    """Um valor fora da grade tem que saturar no bin extremo. Se ele vazasse, o alvo do
    crítico apontaria para o outro lado da grade — erro grande e silencioso."""
    bins = bins_simetricos(41)
    t = two_hot(tf.constant([1e4]), bins).numpy()[0]
    assert t.argmax() == 40


# ----------------------------------------------------------------- unimix / ST
def test_unimix_keeps_the_shape_and_kills_minus_inf():
    lg = tf.constant([[-1e5, 0.0, 1e5, 0.0] * 2])
    out = unimix(lg, grupos=2, classes=4, mistura=0.01)
    assert out.shape == lg.shape
    assert np.isfinite(out.numpy()).all()
    p = tf.nn.softmax(tf.reshape(out, [1, 2, 4]), axis=-1).numpy()
    assert p.min() >= 0.01 / 4 * 0.99, "toda classe fica com pelo menos ~mistura/K"


def test_straight_through_is_one_hot_forward_and_differentiable_backward():
    """As duas metades do truque, medidas separadamente."""
    lg = tf.constant(np.random.randn(6, 4 * 5), tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(lg)
        z, _ = amostra_straight_through(lg, grupos=4, classes=5)
        alvo = tf.reduce_sum(z * 2.0)
    zz = z.numpy().reshape(6, 4, 5)
    np.testing.assert_allclose(zz.sum(axis=-1), 1.0, atol=1e-5)
    assert set(np.unique(zz).round(5)) <= {0.0, 1.0}, "o forward tem que ser exatamente one-hot"
    g = tape.gradient(alvo, lg)
    assert g is not None and np.abs(g.numpy()).sum() > 0, "sem gradiente, o encoder não treina"


# --------------------------------------------------------------------- redes
def test_encoder_and_decoder_round_trip_the_shape():
    enc = build_encoder(10, canais=24)
    dim = enc.output_shape[-1]
    dec = build_decoder(dim, 10, canais=24)
    x = tf.zeros([3, 10, 10, 5])
    assert dec(enc(x)).shape == (3, 10, 10, 5)


def test_recurrent_cell_is_serializable_and_keeps_the_width():
    c = CelulaRecorrente(16)
    h = c(tf.zeros([4, 7]), tf.zeros([4, 16]))
    assert h.shape == (4, 16)
    assert CelulaRecorrente.from_config(c.get_config()).unidades == 16


@pytest.mark.parametrize("preset", sorted(PRESETS_DREAMER))
def test_every_preset_builds_and_trains(preset):
    ag = DreamerV3(cfg(preset=preset, batch_size=2, seq_len=6, horizonte=3))
    ag.iterate()
    assert np.isfinite(ag.iterate()["modelo"])


# ------------------------------------------------------------------- memória
def test_sequence_buffer_shapes():
    b = SequenceBuffer(4, 20, (10, 10, 5), 3)
    for _ in range(12):
        b.add(np.zeros((4, 10, 10, 5), np.float32), np.zeros(4, np.int32),
              np.zeros(4, np.float32), np.ones(4, np.float32),
              np.zeros(4, bool), np.ones((4, 3), bool))
    lote = b.sample(5, 6)
    assert lote["obs"].shape == (5, 6, 10, 10, 5)
    assert lote["act"].shape == (5, 6) and lote["mask"].shape == (5, 6, 3)


def test_sampled_window_never_crosses_the_ring_head():
    """A janela que atravessa a cabeça do anel cola o passo mais novo no mais velho.

    O modelo aprende essa descontinuidade como se fosse física do jogo — e nada avisa.
    O teste marca cada passo com um número crescente e exige que toda janela amostrada
    seja uma sequência contígua desses números.
    """
    b = SequenceBuffer(2, 10, (1,), 3, seed=0)
    for t in range(37):  # dá a volta no anel três vezes e sobra
        b.add(np.full((2, 1), t, np.float32), np.zeros(2, np.int32),
              np.zeros(2, np.float32), np.ones(2, np.float32),
              np.zeros(2, bool), np.ones((2, 3), bool))
    for _ in range(200):
        seq = b.sample(8, 5)["obs"][:, :, 0]
        d = np.diff(seq, axis=1)
        assert (d == 1).all(), f"janela descontínua: {seq[np.where(d != 1)[0][0]]}"


def test_buffer_refuses_a_sequence_longer_than_it_has():
    b = SequenceBuffer(2, 50, (1,), 3)
    b.add(np.zeros((2, 1), np.float32), np.zeros(2, np.int32), np.zeros(2, np.float32),
          np.ones(2, np.float32), np.zeros(2, bool), np.ones((2, 3), bool))
    assert not b.pronto(8)
    with pytest.raises(ValueError, match="sequência pede"):
        b.sample(2, 8)


def test_episode_boundaries_are_kept_not_avoided():
    """Cruzar fim de episódio é permitido — `first` é que marca onde zerar o latente."""
    b = SequenceBuffer(1, 20, (1,), 3, seed=1)
    for t in range(20):
        b.add(np.zeros((1, 1), np.float32), np.zeros(1, np.int32), np.zeros(1, np.float32),
              np.array([0.0 if t == 9 else 1.0], np.float32),
              np.array([t == 10]), np.ones((1, 3), bool))
    achou = any(b.sample(16, 6)["first"].any() for _ in range(20))
    assert achou, "as janelas nunca incluíram um começo de episódio"


# ------------------------------------------------------------------- retornos
def test_lambda_returns_reduce_to_td_zero_when_lambda_is_zero():
    ag = DreamerV3(cfg(lam=0.0, gamma=0.9))
    rew = tf.constant([[1.0], [2.0], [3.0]])
    cont = tf.ones([3, 1])
    v = tf.constant([[10.0], [20.0], [30.0], [40.0]])
    R = ag._retornos_lambda(rew, cont, v).numpy()[:, 0]
    np.testing.assert_allclose(R, [1 + .9 * 20, 2 + .9 * 30, 3 + .9 * 40], rtol=1e-5)


def test_lambda_returns_stop_at_termination():
    """`cont=0` tem que cortar o retorno ali. Sem isso o ator aprende que morrer é neutro."""
    ag = DreamerV3(cfg(lam=1.0, gamma=0.9))
    rew = tf.constant([[1.0], [5.0]])
    cont = tf.constant([[0.0], [1.0]])
    v = tf.constant([[10.0], [20.0], [30.0]])
    R = ag._retornos_lambda(rew, cont, v).numpy()[:, 0]
    assert R[0] == pytest.approx(1.0), "com cont=0 o retorno é só a recompensa"


def test_percentile_matches_numpy():
    x = tf.constant(np.random.default_rng(0).normal(size=(7, 11)), tf.float32)
    for q in (5.0, 50.0, 95.0):
        assert float(_percentil(x, q)) == pytest.approx(
            float(np.percentile(x.numpy(), q, method="lower")), abs=0.05)


# ---------------------------------------------------------------- a avaliação
def test_the_evaluation_policy_actually_remembers():
    """Se o latente não avançasse, a mesma observação daria sempre os mesmos logits — e o
    Dreamer seria medido como uma rede sem memória, ou seja, para baixo."""
    ag = DreamerV3(cfg())
    pol = ag.politica()
    obs, mask = ag.env.reset()
    primeiro = pol(obs, mask)
    pol.apos_passo(np.zeros(len(obs), np.int32), np.zeros(len(obs), bool))
    segundo = pol(obs, mask)
    assert not np.allclose(primeiro, segundo), "o estado recorrente não avançou"


def test_apos_passo_resets_the_latent_on_death():
    """Depois de `done`, a parte determinística do latente tem que voltar ao início.

    A comparação é em `h`, não nos logits: `z` é amostrado, então dois estados idênticos
    dão amostras diferentes. `h` é determinístico e é o que carrega a história.
    """
    ag = DreamerV3(cfg())
    pol = ag.politica()
    obs, mask = ag.env.reset()
    n = len(obs)
    pol(obs, mask)
    h_inicial = pol.h.numpy().copy()

    for _ in range(4):
        pol.apos_passo(np.zeros(n, np.int32), np.zeros(n, bool))
        pol(obs, mask)
    assert not np.allclose(pol.h.numpy(), h_inicial), "sem morte, `h` tem que ter andado"

    pol.apos_passo(np.zeros(n, np.int32), np.ones(n, bool))
    pol(obs, mask)
    np.testing.assert_allclose(pol.h.numpy(), h_inicial, atol=1e-5)


def test_evaluate_calls_the_hook_when_the_policy_has_one():
    from snakeai.eval import evaluate

    ag = DreamerV3(cfg())
    pol = ag.politica()
    chamadas = []
    original = pol.apos_passo

    def espia(acoes, done):
        chamadas.append(int(done.sum()))
        original(acoes, done)

    pol.apos_passo = espia
    stats, _ = evaluate(pol, episodes=20, num_envs=10, max_steps=2000)
    assert chamadas, "`evaluate` não chamou `apos_passo`"
    assert stats["episodes"] == 20


def test_evaluate_zera_o_latente_na_entrada():
    """Cada `evaluate` abre um `VecSnake` novo — a política tem que começar sem memória.

    `_garante` só zerava o estado quando o **tamanho** do lote mudava, e o `verdict` roda
    **três** avaliações seguidas com o mesmo objeto de política e o mesmo número de
    ambientes. Da segunda em diante, o primeiro episódio começava com o `(h, z)` do último
    episódio da avaliação anterior — um número mais baixo por defeito de medição, no lugar
    exato onde o Dreamer já é suspeito de ser subestimado.

    A prova não pode ser "os logits se repetem": o latente do Dreamer é **amostrado**, e
    duas avaliações não dão o mesmo número nem partindo do mesmo estado. São duas
    afirmações separadas — que `evaluate` chama o gancho antes do primeiro passo, e que o
    gancho de fato zera o estado.
    """
    from snakeai.eval import evaluate

    ag = DreamerV3(cfg())
    pol = ag.politica()
    eventos = []

    def chamador(obs, mask):
        eventos.append("passo")
        return pol(obs, mask)

    chamador.apos_passo = pol.apos_passo
    chamador.reiniciar = lambda: (eventos.append("reiniciar"), pol.reiniciar())[1]

    evaluate(chamador, episodes=10, num_envs=10, max_steps=200, seed=123)
    assert eventos[0] == "reiniciar", (
        "`evaluate` não zerou a política antes do primeiro passo: " + str(eventos[:3]))
    assert eventos.count("reiniciar") == 1, "zerou no meio da avaliação"

    # e o gancho zera de verdade: depois da avaliação o latente andou
    assert float(np.abs(pol.h.numpy()).max()) > 0.0
    pol.reiniciar()
    assert pol.n is None
    pol._garante(10)
    assert float(np.abs(pol.h.numpy()).max()) == 0.0
    assert float(np.abs(pol.z.numpy()).max()) == 0.0
    assert pol.first.all(), "o `first` do RSSM não voltou a marcar início de episódio"


def test_evaluate_nao_exige_o_reiniciar():
    """O gancho é opcional: quem não tem estado não precisa expor nada."""
    from snakeai.eval import evaluate

    ag = DreamerV3(cfg())
    pol = ag.politica()

    def sem_gancho(obs, mask):
        return pol(obs, mask)
    sem_gancho.apos_passo = pol.apos_passo
    assert not hasattr(sem_gancho, "reiniciar")
    stats, _ = evaluate(sem_gancho, episodes=10, num_envs=10, max_steps=500)
    assert stats["episodes"] == 10


def test_o_ator_do_dreamer_exporta():
    """`self.model` do Dreamer é o **ator**, e o ator recebe `(B, deter + dim_z)`.

    A sondagem do exportador era fixa em `(1, b, b, canais)`; com `canais_do_modelo`
    devolvendo 1.280 para o ator, ela montava um `(1, 10, 10, 1280)` que ele recusa. O
    `ValueError` chegava na **penúltima célula** do `09_dreamerv3`, depois do treino
    inteiro. Ver `snakeai.export.entradas_de_sondagem`.
    """
    import tempfile                                            # noqa: PLC0415

    from snakeai.export import export_model                    # noqa: PLC0415

    ag = DreamerV3(cfg())
    com_memoria = hasattr(ag.politica(), "apos_passo")
    with tempfile.TemporaryDirectory() as d:
        rel = export_model(ag.model, out_dir=d, formatos=("fp32",),
                           validar=not com_memoria)
    assert rel["tf_ms"] > 0.0 and rel["fp32_ms"] > 0.0
    assert rel["entradas"] == [[ag.dim_estado]]


def test_evaluate_still_works_for_memoryless_policies():
    """A extensão do `evaluate` não pode exigir o gancho de quem não tem estado."""
    from snakeai.eval import evaluate

    def sem_memoria(obs, mask):
        return np.where(mask, 0.0, -1e9).astype(np.float32)

    assert not hasattr(sem_memoria, "apos_passo")
    stats, _ = evaluate(sem_memoria, episodes=20, num_envs=10, max_steps=2000)
    assert stats["episodes"] == 20


# ------------------------------------------------------------------- integração
def test_dreamerv3_trains_and_reports_the_pieces():
    ag = DreamerV3(cfg())
    for _ in range(3):
        s = ag.iterate()
    for chave in ("modelo", "ator", "critico", "recon", "kl_dyn", "kl_rep",
                  "rew_sonho", "train_ratio"):
        assert chave in s and np.isfinite(s[chave]), chave


def test_the_recorded_model_is_the_actor():
    """Um modelo do mundo excelente com um ator ruim vale zero na arena. O checkpoint tem
    que guardar o que a arena mede."""
    ag = DreamerV3(cfg())
    assert ag.model is ag.ator


def test_dreamerv3_belongs_to_the_world_model_family():
    assert "dreamerv3" in ORDEM_ALGORITMOS
    assert familia_de("dreamerv3") == familia_de("muzero") == "modelo"


def test_the_dream_always_leaves_one_action_available():
    """Um estado imaginado onde a máscara prevista zera as três ações é artefato do modelo.
    Se o softmax recebesse três `-inf`, viraria NaN e o treino morreria sem explicação."""
    ag = DreamerV3(cfg())
    ag.iterate()
    estado0 = tf.zeros([6, ag.dim_estado])
    estados, logps, ent, rew, cont = ag._sonha(estado0)
    assert np.isfinite(logps.numpy()).all() and np.isfinite(ent.numpy()).all()
    assert estados.shape[0] == ag.cfg.horizonte + 1
    # `H+1` estados mas `H` recompensas: cada uma é avaliada em `(s_t, a_t)`, e do último
    # estado não sai ação nenhuma — dele sai só o valor que fecha o retorno λ.
    assert rew.shape[0] == cont.shape[0] == ag.cfg.horizonte
    assert np.isfinite(rew.numpy()).all()
    assert ((cont.numpy() >= 0.0) & (cont.numpy() <= 1.0)).all()


# ------------------------------------------- as cabeças precisam ver a ação
def test_reward_and_continue_heads_depend_on_the_action():
    """Sem a ação, estas duas cabeças previam a média sobre ações — e a média é inútil aqui.

    Comer é entrar na célula da comida; morrer é escolher a ação letal. As duas dependem
    **inteiramente** de qual das 3 ações foi tomada. Uma cabeça que só vê o estado, com a
    comida ao lado, não pode dizer mais que "1/3 de chance", e no sonho ir na direção da
    comida não rende mais que fugir dela. Medido antes do conserto: previsão `0,0010` para
    `r=+1` e `0,0010` para `r=0`, em 30 mil estados de teste.
    """
    cab = build_cabecas(dim_estado=32, largura=16, n_bins=41)
    estado = tf.random.stateless_normal([4, 32], seed=(1, 2))
    saidas = [cab([estado, tf.one_hot(tf.fill([4], a), N_ACTIONS)]) for a in range(3)]
    for i in range(1, 3):
        assert not np.allclose(saidas[0][0].numpy(), saidas[i][0].numpy())
        assert not np.allclose(saidas[0][1].numpy(), saidas[i][1].numpy())


def test_the_mask_head_does_not_take_the_action():
    """A máscara é do **estado**: no sonho ela tem que existir antes de escolher a ação,
    senão não há o que mascarar. É por isso que mora separada das outras duas."""
    ag = DreamerV3(cfg())
    estado = tf.zeros([3, ag.dim_estado])
    assert ag.mascara(estado).shape == (3, N_ACTIONS)
    assert ag.mascara in [m for m in [ag.mascara]]          # existe como modelo próprio
    assert all(v is not None for v in ag.mascara.trainable_variables)


def test_the_mask_head_is_trained():
    """`_vars_modelo` tem que incluir a cabeça de máscara. Se ela ficar de fora, o sonho roda
    com a máscara da inicialização para sempre — e sem erro nenhum."""
    ag = DreamerV3(cfg())
    ids = {id(v) for v in ag._vars_modelo()}
    assert {id(v) for v in ag.mascara.trainable_variables} <= ids
    assert {id(v) for v in ag.cabecas.trainable_variables} <= ids


# ------------------------------------- o sonho depois de uma morte imaginada
def test_dreamed_steps_after_a_predicted_death_get_zero_weight():
    """Depois de uma morte imaginada o rollout continua rodando, mas aqueles estados não
    existem. Treinar ator e crítico neles é ensinar sobre um mundo que não há.

    O peso é `cumprod(γ·c)/γ` sobre a continuação deslocada de um: o primeiro passo sempre
    conta (ele é o estado de partida, que veio do posterior e é real), e a partir daí cada
    passo herda γ vezes a probabilidade de ter sobrevivido aos anteriores. É a forma da
    referência (`models/dreamer_model.py:262`); o γ daqui desconta **entre** passos
    imaginados na média da perda, que é grandeza diferente do γ de dentro do retorno λ.
    """
    g = 0.9
    cont = tf.constant([[1.0], [1.0], [0.0], [1.0], [1.0]])
    pesos = (tf.math.cumprod(
        g * tf.concat([tf.ones_like(cont[:1]), cont[:-1]], axis=0), axis=0) / g).numpy()[:, 0]
    np.testing.assert_allclose(pesos, [1.0, g, g ** 2, 0.0, 0.0], rtol=1e-6)
    assert pesos[0] == 1.0, "o estado de partida é real e pesa 1"


def test_the_dream_weights_appear_in_the_stats():
    """`peso_sonho` e `cont_sonho` no registro: sem eles, um sonho onde tudo morre no passo 1
    fica indistinguível de um onde nada morre, e os dois dão perdas parecidas."""
    ag = DreamerV3(cfg())
    for _ in range(3):
        st = ag.iterate()
    for chave in ("peso_sonho", "cont_sonho"):
        assert chave in st and np.isfinite(st[chave])
    assert 0.0 <= st["peso_sonho"] <= 1.0
    assert 0.0 <= st["cont_sonho"] <= 1.0


# ------------------------------------------- o que fazia a GPU ficar parada
def test_the_training_step_runs_as_a_graph_not_in_eager():
    """O desenrolamento do RSSM é um laço Python de `seq_len` passos e o sonho é outro de
    `horizonte`. Em modo eager isso vira milhares de kernels minúsculos e sequenciais, e
    numa GPU o custo é latência de lançamento, não cálculo — a placa fica ociosa esperando
    o Python. Medido: 1.910 ms → 95 ms na perda do modelo, 20×.
    """
    ag = DreamerV3(cfg())
    assert isinstance(ag._grafo, tf.types.experimental.GenericFunction), \
        "o passo de gradiente tem que estar dentro de um `tf.function`"


def test_the_return_scale_survives_graph_mode():
    """`self._escala_ret` como `float` seria atualizado só na traçagem e congelaria ali.

    Nada quebraria: o ator seguiria dividindo a vantagem por uma escala da primeira
    iteração, e a normalização por percentis — que existe justamente porque o retorno vai
    de ~1 a ~50 — deixaria de normalizar. Silencioso, e cara.
    """
    ag = DreamerV3(cfg())
    assert isinstance(ag._escala_ret, tf.Variable)
    antes = float(ag._escala_ret)
    for _ in range(4):
        ag.iterate()
    assert float(ag._escala_ret) != antes, "a escala não está sendo atualizada em grafo"


# ------------------------------------------------------------- o train ratio
def test_train_ratio_is_the_knob_and_train_steps_is_derived():
    """Expor a razão, e não o número de passos, é o que a mantém significando o mesmo
    quando `num_envs` muda — com `train_steps` fixo, dobrar os ambientes metade o
    aprendizado sem que nada avise."""
    for envs, coleta in ((64, 16), (16, 8), (128, 4)):
        c = DreamerV3Config(train_ratio=4.0, num_envs=envs, collect_steps=coleta)
        real = c.train_steps * c.batch_size * c.seq_len / (coleta * envs)
        assert real == pytest.approx(4.0, rel=0.25), \
            f"{envs} ambientes × {coleta}: razão real {real:.2f}"


def test_train_steps_can_still_be_pinned_for_an_ablation():
    c = DreamerV3Config(train_steps=3)
    assert c.train_steps == 3


def test_the_default_ratio_is_high_enough_to_actually_learn():
    """O padrão anterior era 0,5 — meia transição revisitada por passo de ambiente.

    Com ele, 400 mil passos deixavam o agente no piso aleatório, porque o modelo do mundo
    quase não era treinado. O Dreamer é um algoritmo que troca computação por amostras;
    com razão abaixo de 1 ele perde as duas coisas.
    """
    assert DreamerV3Config().train_ratio >= 2.0
    assert DreamerV3Config().train_steps >= 4


def test_the_collect_step_also_runs_as_a_graph():
    """A coleta era 99% overhead de despacho: 7,7 ms de ambiente contra 603 ms de modelo.

    Cada passo chama encoder, posterior, GRU e ator. Em eager são quatro despachos
    separados sobre um lote pequeno; numa GPU cada um espera o Python, e como o treino já
    está em grafo é a **coleta** que passa a segurar a placa ociosa.
    """
    ag = DreamerV3(cfg())
    assert isinstance(ag._grafo_politica, tf.types.experimental.GenericFunction)


def test_the_policy_step_is_pure_so_it_can_be_traced():
    """`(h, z)` entram e saem como tensores em vez de virar atributo.

    Atribuir a `self` dentro de um `tf.function` acontece **só na traçagem**: o latente
    congelaria no da primeira iteração e o agente agiria para sempre com o estado inicial,
    sem erro nenhum.
    """
    ag = DreamerV3(cfg())
    ag.collect()          # sem isto, `primeiro` é todo True e `h` sai zerado por definição
    obs, mask = ag.obs, ag.mask
    h0, z0 = ag._h, ag._z
    a, h, z = ag._passo_de_politica(
        h0, z0, tf.one_hot(ag._ultima_acao, 3), tf.convert_to_tensor(ag._primeiro),
        tf.convert_to_tensor(obs, tf.float32), tf.convert_to_tensor(mask))
    assert a.shape == (ag.cfg.num_envs,)
    assert not np.allclose(h.numpy(), h0.numpy()), "o estado devolvido tem que avançar"
    assert ag._h is h0, "e a função não pode ter trocado o atributo de `self`"


def test_the_latent_keeps_advancing_across_collect_calls():
    """O contrapeso do teste acima: puro não pode virar sem memória."""
    ag = DreamerV3(cfg())
    ag.collect()
    h1 = ag._h.numpy().copy()
    ag.collect()
    assert not np.allclose(ag._h.numpy(), h1)


def test_the_evaluation_policy_uses_the_same_graph():
    """A avaliação são 1.000 episódios de centenas de passos. Em eager, o protocolo
    oficial custaria mais que um pedaço do treino."""
    pol = DreamerV3(cfg()).politica()
    assert isinstance(pol._grafo, tf.types.experimental.GenericFunction)


# ======================================================================================
# Os seis desvios do canônico que `docs/DREAMERV3.md` mediu contra o
# `sven1977/dreamer_v3`. Um teste por desvio — o que falha no código anterior — mais um
# contrapeso onde o desvio era de gradiente e não de valor, porque nesses o número
# reportado era o mesmo dos dois lados e só a derivada mudava.
# ======================================================================================

# ------------------------------------------------------------- §2.1 free bits
def test_free_bits_clip_each_element_and_not_the_mean():
    """`maximum(1, mean(kl))` não é free bits — é um interruptor.

    A referência clipa **cada elemento** (`losses/world_model_losses.py:118-146`), para
    desligar o termo onde ele já está bem minimizado. Clipando a média, um lote em que quase
    todo elemento já convergiu e um só ainda tem KL alta vira uma **constante**: a perda não
    depende mais de nenhum logit, e o gradiente é exatamente zero. O modelo para de aprender
    a prever sem que nada indique isso — e é o oposto do que o piso deveria fazer.
    """
    uniforme = [[0.25, 0.25, 0.25, 0.25]]
    q = tf.Variable(tf.math.log(tf.constant([uniforme] * 3 + [[[.97, .01, .01, .01]]])))
    p = tf.math.log(tf.constant([uniforme] * 4))

    with tf.GradientTape(persistent=True) as tape:
        kl = DreamerV3._kl(q, p)                    # (4,) — três zeros e um ~1,22
        na_media = tf.maximum(1.0, tf.reduce_mean(kl))          # como era
        elemento = tf.reduce_mean(tf.maximum(1.0, kl))          # como a referência faz

    assert float(tf.reduce_mean(kl)) < 1.0 < float(kl[3]), "o cenário é o que importa aqui"
    assert float(na_media) == pytest.approx(1.0), "clipando a média, a perda é constante"
    assert float(elemento) > float(na_media)

    g_media = tape.gradient(na_media, q)
    g_elemento = tape.gradient(elemento, q)
    assert g_media is None or float(tf.reduce_max(tf.abs(g_media))) == 0.0, \
        "clipando a média o gradiente some por completo"
    assert float(tf.reduce_max(tf.abs(g_elemento))) > 0.0, \
        "elemento a elemento, quem ainda está acima do piso continua sendo treinado"


def test_the_world_model_loss_uses_the_elementwise_free_bits():
    """O contrapeso do teste acima, no caminho de verdade: com `kl_free` altíssimo, a KL
    reportada tem que saturar **no piso**, e não em algo abaixo dele."""
    ag = DreamerV3(cfg(kl_free=50.0))
    for _ in range(3):
        st = ag.iterate()
    assert st["kl_dyn"] == pytest.approx(50.0, rel=1e-3)
    assert st["kl_rep"] == pytest.approx(50.0, rel=1e-3)


# ------------------------------------------- §2.2 o alvo vem do crítico rápido
def _fixa_o_valor(critico, bins, valor):
    """Empurra toda a massa do crítico para o bin de `symlog(valor)`, seja qual for o estado."""
    saida = [c for c in critico.layers if c.name.endswith("_out")][-1]
    saida.bias.assign(20.0 * two_hot(symlog(tf.constant([float(valor)])), bins)[0])


def test_the_lambda_returns_come_from_the_fast_critic_not_from_the_ema():
    """Bootstrapar do crítico lento é DreamerV2.

    Na v3 o alvo do retorno λ e o baseline da vantagem saem do crítico **rápido**
    (`training/train_one_step.py:160-167`; `losses/actor_loss.py`), e a EMA aparece num lugar
    só: o regularizador da perda do crítico. Com `critico_ema = 0,98`, usar o lento como alvo
    custa ~50 atualizações de defasagem — silenciosas, porque o número continua finito e a
    curva continua subindo, só que mais devagar.

    O teste separa as duas redes por um valor absurdo e olha para quem o retorno obedece.
    """
    ag = DreamerV3(cfg(horizonte=3, gamma=1.0))
    estado0 = tf.zeros([8, ag.dim_estado])
    base = float(ag._perda_ator_critico(estado0)[2]["retorno"])
    assert abs(base) < 1.0, "os dois críticos nascem em zero"

    _fixa_o_valor(ag.critico_alvo, ag.bins, 50.0)
    so_a_ema = float(ag._perda_ator_critico(estado0)[2]["retorno"])
    assert abs(so_a_ema - base) < 1.0, "mexer só na EMA não pode mover o alvo do retorno"

    _fixa_o_valor(ag.critico, ag.bins, 50.0)
    com_o_rapido = float(ag._perda_ator_critico(estado0)[2]["retorno"])
    # não 50: a cabeça de continuação nasce em `sigmoid(0) = 0,5`, e o retorno λ desconta por
    # ela a cada passo imaginado — com `H = 3` isso corta o valor do fim em ~4×. O que o
    # teste afirma é a **fonte** do alvo, e 12 contra 0 já é inequívoco.
    assert com_o_rapido > 5.0, "o retorno tem que seguir o crítico rápido"


# ------------------------------------------------------ §2.3 a EMA nasce igual
def test_the_slow_critic_starts_as_a_copy_of_the_fast_one():
    """`init_ema()` da referência (`models/critic_network.py:84-91`).

    Sem a cópia, os dois nascem de sorteios independentes e só convergem pela EMA — ~200
    atualizações com `d = 0,98`. Nesse período o regularizador do crítico puxa para uma rede
    aleatória que não tem relação nenhuma com a que está sendo treinada.
    """
    ag = DreamerV3(cfg())
    for a, b in zip(ag.critico_alvo.get_weights(), ag.critico.get_weights()):
        np.testing.assert_allclose(a, b)

    # e continua sendo uma EMA, não um alias: um passo de treino tem que separá-las
    for _ in range(3):
        ag.iterate()
    assert any(not np.allclose(a, b) for a, b in
               zip(ag.critico_alvo.get_weights(), ag.critico.get_weights()))


# ------------------------------------------------------- §2.4 unimix no ator
def test_unimix_reaches_the_actor_without_leaking_onto_an_illegal_action():
    """A mistura de 1% é uniforme **sobre as ações legais**, e não sobre as três.

    O paper manda aplicá-la também na rede do ator, e a referência faz exatamente isso
    (`models/actor_network.py:82-95`). Aqui não chegava, e o log da execução de 5 M mostra o
    preço: a entropia do sonho caiu para 0,19 (de um máximo de 1,099) antes dos 550 mil
    passos e ficou lá — o ator se comprometeu enquanto o modelo do mundo ainda era ruim.

    A diferença em relação à referência é a máscara: misturar uniforme sobre as **três**
    ações poria 1% de massa num movimento que mata no passo seguinte.
    """
    logits = tf.constant([[10.0, 0.0, -10.0]])
    mask = tf.constant([[True, True, False]])
    p = tf.exp(unimix_acoes(logits, mask, 0.01)).numpy()[0]

    assert p[2] == 0.0, "a ação ilegal tem que continuar com massa exatamente zero"
    assert p.sum() == pytest.approx(1.0, abs=1e-5)
    assert p[1] == pytest.approx(0.01 / 2, rel=0.05), "mistura/|legais| na ação quase morta"

    sem_mistura = tf.nn.softmax(tf.where(mask, logits, -1e9)).numpy()[0]
    assert sem_mistura[1] < 1e-4 < p[1], "é isto que a mistura conserta"
    assert int(np.argmax(p)) == int(np.argmax(sem_mistura)), \
        "uniforme sobre as legais não muda o argmax — a avaliação gulosa mede a mesma coisa"


def test_the_dream_actor_keeps_a_floor_of_entropy():
    """O efeito no lugar onde ele importa: por mais saturado que o ator fique, a entropia do
    sonho não pode ir a zero, senão a REINFORCE deixa de receber gradiente das outras ações."""
    ag = DreamerV3(cfg())
    saida = [c for c in ag.ator.layers if c.name.endswith("_out")][-1]
    saida.bias.assign(tf.constant([50.0, -50.0, -50.0]))
    ent = float(tf.reduce_mean(ag._sonha(tf.zeros([64, ag.dim_estado]))[2]))
    # sem a mistura, `softmax([50, -50, -50])` dá entropia da ordem de 1e-42
    assert ent > 1e-3, "com o ator saturado e sem unimix, a entropia zera"


# --------------------------------------- §2.5 a fome não treina a cabeça de recompensa
def _lote_de_teste(ag, B=2, trunc=0.0, rew=-0.5):
    T = ag.cfg.seq_len
    return {
        "obs": tf.zeros([B, T, ag.cfg.board_size, ag.cfg.board_size, N_CHANNELS]),
        "act": tf.zeros([B, T], tf.int32),
        "rew": tf.fill([B, T], float(rew)),
        "cont": tf.ones([B, T]),
        "first": tf.zeros([B, T], tf.bool),
        "mask": tf.ones([B, T, N_ACTIONS], tf.bool),
        "trunc": tf.fill([B, T], float(trunc)),
    }


def test_starved_steps_are_excluded_from_the_reward_target():
    """A `−0,5` da fome (`vec_snake.py:307`) tem uma causa que a observação não carrega.

    A cabeça de recompensa é condicionada em `(s, a)` e não vê o relógio: para ela, estados
    visualmente idênticos rendem `0` quase sempre e `−0,5` de vez em quando, sem causa. Ela
    aprende o único ajuste possível — um risco negativo constante espalhado por todo o espaço
    de estados. O `cont` já estava protegido; a recompensa não estava.
    """
    ag = DreamerV3(cfg())
    _, so_fome, _ = ag._perda_modelo(_lote_de_teste(ag, trunc=1.0))
    _, sem_fome, _ = ag._perda_modelo(_lote_de_teste(ag, trunc=0.0))
    assert float(so_fome["rec"]) == 0.0, "um lote todo truncado não treina a cabeça"
    assert float(sem_fome["rec"]) > 0.0

    # e o resto da perda continua valendo: a observação do passo truncado é real
    assert float(so_fome["recon"]) > 0.0 and float(so_fome["cont"]) > 0.0


def test_the_buffer_keeps_truncation_separate_from_continuation():
    """Três campos, três significados: `first` é fronteira, `cont` é terminação, `trunc` é
    truncamento. Colapsar dois deles num só é o §2.13 do `REVISAO_ALGORITMOS.md` — o defeito
    que custou o Rainbow inteiro — em outro arquivo."""
    b = SequenceBuffer(1, 20, (1,), 3, seed=0)
    for t in range(12):
        fome = t == 5
        b.add(np.zeros((1, 1), np.float32), np.zeros(1, np.int32), np.zeros(1, np.float32),
              np.ones(1, np.float32),                       # cont=1: o episódio continuaria
              np.array([t == 6]),                           # mas a fronteira é no passo 6
              np.ones((1, 3), bool),
              np.array([1.0 if fome else 0.0], np.float32))
    assert b.trunc[0, 5] == 1.0 and b.cont[0, 5] == 1.0 and not b.first[0, 5]
    assert b.first[0, 6] and b.trunc[0, 6] == 0.0
    assert b.sample(4, 6)["trunc"].shape == (4, 6)


def test_the_buffer_still_accepts_a_caller_that_ignores_truncation():
    """O campo é opcional: quem não trunca não precisa saber que ele existe."""
    b = SequenceBuffer(2, 10, (1,), 3)
    b.add(np.zeros((2, 1), np.float32), np.zeros(2, np.int32), np.zeros(2, np.float32),
          np.ones(2, np.float32), np.zeros(2, bool), np.ones((2, 3), bool))
    assert b.trunc[:, 0].tolist() == [0.0, 0.0]


# ------------------------------------------------------- §2.6 norma global
def test_the_optimizers_clip_the_global_norm_and_not_each_tensor():
    """`clipnorm` do Keras corta **cada tensor separadamente**, e 100 por tensor não morde em
    rede nenhuma deste repositório: o limite estava inativo. A norma global de um RSSM
    desenrolado por `seq_len` passos, essa sim passa de 100 — e é ela que a referência clipa
    (`training/train_one_step.py:82,216-227`).
    """
    ag = DreamerV3(cfg())
    for opt in (ag.opt_modelo, ag.opt_ator, ag.opt_critico):
        assert opt.global_clipnorm == ag.cfg.max_grad_norm
        assert opt.clipnorm is None


def test_the_world_model_and_the_actor_critic_use_different_epsilons():
    """A referência usa `1e-8` no modelo do mundo e `1e-5` no ator e no crítico
    (`models/world_model.py:124` contra `models/actor_network.py:60`), e Adam **puro** — não
    AdamW: decaimento de peso contínuo sobre uma recorrência não é neutro e não estava
    declarado como desvio em lugar nenhum."""
    ag = DreamerV3(cfg())
    assert ag.cfg.optimizer == "adam"
    assert float(ag.opt_modelo.epsilon) == pytest.approx(1e-8)
    assert float(ag.opt_ator.epsilon) == float(ag.opt_critico.epsilon) == pytest.approx(1e-5)
    assert not hasattr(ag.opt_modelo, "weight_decay") or not ag.opt_modelo.weight_decay


# --------------------------------------------------------- §1 orçamento de gradiente
def test_the_default_budget_matches_what_the_5m_run_showed_was_missing():
    """A execução de 5 M com razão 4 fechou em 36,98 com a curva de avaliação **linear até o
    último ponto** (33,9 → 36,4 → 36,98). Uma curva que não dobra no fim do orçamento não
    terminou de aprender: ficou sem atualizações. Todos os `examples/*.yaml` da referência
    usam 512 ou 1024.
    """
    c = DreamerV3Config()
    assert c.train_ratio >= 16.0
    passos_de_gradiente = 5_000_000 / (c.collect_steps * c.num_envs) * c.train_steps
    assert passos_de_gradiente > 100_000, f"só {passos_de_gradiente:.0f} atualizações"
    # e a memória não pode crescer junto: o produto é o que importa, não o fator
    assert c.num_envs * c.memory_size == pytest.approx(512_000, rel=0.1)


# ======================================================================================
# §7 do `docs/DREAMERV3.md` — o que sobrou do paper depois dos seis desvios.
# Tudo aqui é **braço de ablação** (`91_dreamerv3_ablacoes`): o padrão continua sendo o
# que produziu 64,37, e estes testes existem para garantir isso — que os knobs novos
# nascem desligados e que ligá-los constrói e treina.
# ======================================================================================

def test_the_paper_arms_are_all_off_by_default():
    """O braço principal não pode mudar de comportamento porque uma ablação foi escrita.

    A execução de 64,37 é o controle das seis que vêm depois; se o padrão andar junto, não
    há contra o que comparar e as duas curvas viram anedota.
    """
    c = DreamerV3Config()
    assert c.preset == "dreamer_small", "o latente 32×32 é braço, não padrão"
    assert c.norma == "grupo"
    assert c.pre_gru_normalizado is False
    assert c.max_grad_norm_modelo == c.max_grad_norm == 100.0


def test_the_world_model_gets_its_own_gradient_clip():
    """`world_model_grad_clip = 1000` contra `actor/critic = 100`
    (`ref:run_experiment.py:246-250`).

    Aqui os três herdavam 100 — que era inofensivo enquanto o `clipnorm` do Keras cortava
    por tensor e nunca mordia, e passou a ser um limite de verdade quando virou norma
    global. Medido no lote do contrato: a norma do modelo do mundo fica em 384 (mín. 277,
    máx. 649) e **100% dos passos** batem em 100; o ator fica em 0,2 e o crítico em 2,6.
    """
    ag = DreamerV3(cfg(max_grad_norm_modelo=1000.0))
    assert ag.opt_modelo.global_clipnorm == 1000.0
    assert ag.opt_ator.global_clipnorm == ag.opt_critico.global_clipnorm == 100.0


def test_the_gradient_norms_before_clipping_are_recorded():
    """Sem elas, `max_grad_norm` é um número que ninguém consegue justificar a partir do
    registro: o passo aplicado já saiu escalado, e o log não guardava por quanto."""
    ag = DreamerV3(cfg())
    for _ in range(3):
        st = ag.iterate()
    for chave in ("norma_modelo", "norma_ator", "norma_critico"):
        assert chave in st and np.isfinite(st[chave]) and st[chave] > 0.0, chave


@pytest.mark.parametrize("preset", ["dreamer_tiny", "dreamer_small", "dreamer_base",
                                    "dreamer_small_32x32"])
def test_the_latent_size_is_the_one_the_preset_declares(preset):
    d = PRESETS_DREAMER[preset]
    ag = DreamerV3(cfg(preset=preset, batch_size=2, seq_len=6, horizonte=3))
    assert ag.dim_z == d["grupos"] * d["classes"]
    assert ag.dim_estado == d["deter"] + ag.dim_z
    assert np.isfinite(ag.iterate()["memoria"])


def test_the_paper_keeps_the_latent_at_32x32_at_every_size():
    """`ref:utils/model_dimensions.py`: `get_num_z_categoricals` e `get_num_z_classes`
    devolvem **32** de XXS a XL — só `h`, a largura densa e o multiplicador da CNN escalam.
    O `dreamer_small` daqui encolheu o latente junto com o resto; o braço `latente32x32`
    desfaz isso sem mexer no resto do tamanho."""
    pequeno, fiel = PRESETS_DREAMER["dreamer_small"], PRESETS_DREAMER["dreamer_small_32x32"]
    assert fiel["grupos"] == fiel["classes"] == 32
    for k in ("deter", "largura", "canais"):
        assert fiel[k] == pequeno[k], f"o braço do latente não pode mexer em {k}"


def test_the_layernorm_arm_actually_swaps_the_normalization():
    """A referência usa LayerNorm em toda parte, inclusive nas convoluções
    (`ref:models/components/cnn_atari.py:72-84`). A diferença não é cosmética num 10×10: a
    `GroupNormalization` normaliza por grupo de canais **dentro de cada posição**, e a
    `LayerNormalization` normaliza sobre canais e posições de uma vez."""
    tipos = lambda ag: {type(c).__name__ for m in (ag.encoder, ag.decoder)
                        for c in m.layers}
    assert "GroupNormalization" in tipos(DreamerV3(cfg()))
    fiel = DreamerV3(cfg(norma="camada"))
    assert "LayerNormalization" in tipos(fiel) and "GroupNormalization" not in tipos(fiel)
    assert np.isfinite(fiel.iterate()["memoria"])


def test_the_pre_gru_block_is_a_bare_projection_by_default():
    """`ref:models/components/sequence_model.py:36-41` põe um MLP de uma camada antes da
    GRU, e `MLP` ali é `Dense → LayerNorm → SiLU` (`ref:models/components/mlp.py:44-80`).
    Aqui era um `Dense` cru: a única porta por onde `z` e a ação entram na recorrência era
    uma projeção **linear** de um one-hot esparso."""
    cru = DreamerV3(cfg()).entrada_gru
    fiel = DreamerV3(cfg(pre_gru_normalizado=True)).entrada_gru
    assert len(cru.trainable_variables) == 1, "só o kernel do Dense, sem bias nem norma"
    assert len(fiel.trainable_variables) == 3, "kernel + os dois da LayerNorm"
    tipos = lambda m: [type(c).__name__ for c in m.layers]
    assert "LayerNormalization" not in tipos(cru) and "Activation" not in tipos(cru)
    assert "LayerNormalization" in tipos(fiel) and "Activation" in tipos(fiel)


def test_the_full_paper_arm_builds_and_trains():
    """Os quatro juntos — o braço `fiel_ao_paper`. É o que a próxima execução roda."""
    ag = DreamerV3(cfg(preset="dreamer_small_32x32", norma="camada",
                       pre_gru_normalizado=True, max_grad_norm_modelo=1000.0,
                       batch_size=2, seq_len=6, horizonte=3))
    assert ag.dim_estado == 256 + 32 * 32
    for _ in range(3):
        st = ag.iterate()
    assert np.isfinite(st["modelo"]) and np.isfinite(st["norma_modelo"])
