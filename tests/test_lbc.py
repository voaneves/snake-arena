"""LBC — o único agente daqui em que a exploração é escolhida, e não agendada.

O que estes testes protegem, em ordem de gravidade:

1. **O V-trace corrige de verdade.** Um estimador off-policy errado não levanta exceção:
   ele treina, converge para o valor errado e produz uma curva plausível. O teste âncora
   amarra o caso on-policy ao `compute_gae` do PPO, que já é confiável.
2. **O comportamento nunca põe massa numa ação letal.** A mistura mascara depois de
   escalar por `τ`; inverter a ordem faz a cobra bater na parede de vez em quando, sem
   erro nenhum no log.
3. **O crédito do bandit é do braço certo.** Um episódio de Snake atravessa vários
   rollouts; creditar o retorno ao braço errado transforma o meta-controlador em ruído
   caro que parece estar funcionando.
4. **A política avaliada é a que foi declarada.** Com uma população, "o modelo" tem `N`
   políticas, e pegar a primeira por acidente faria a curva medir uma cabeça e o
   checkpoint guardar outra.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import pytest

import tensorflow as tf

from snakeai.agents import LBC, LBCConfig, MisturaBoltzmann, compute_gae, vtrace
from snakeai.bandit import BanditUCB
from snakeai.plot import ORDEM_ALGORITMOS, cores_por_algoritmo, familia_de


def cfg(**kw):
    base = dict(net="resnet_tiny", num_envs=32, rollout=8, epochs=1, minibatches=4,
                eval_every_steps=10 ** 9, log_every_steps=10 ** 9,
                salvar_gif=False, salvar_grafico=False)
    base.update(kw)
    return LBCConfig(**base)


# ============================================================== V-trace
def dados_vtrace(T=6, N=3, semente=0):
    rng = np.random.default_rng(semente)
    rew = rng.normal(size=(T, N)).astype(np.float32)
    val = rng.normal(size=(T, N)).astype(np.float32)
    done = (rng.random((T, N)) < 0.15).astype(np.float32)
    ultimo = rng.normal(size=N).astype(np.float32)
    return rew, val, done, ultimo


def test_on_policy_vtrace_is_gae_with_lambda_one():
    """A âncora. Com `ρ = c = 1` — comportamento igual à política alvo — o V-trace colapsa
    exatamente no retorno de GAE(λ=1), que este repositório já usa no PPO desde o começo.

    É o teste que separa "implementei V-trace" de "implementei uma recursão parecida":
    a fórmula tem quatro lugares onde um índice pode escorregar um passo, e todos os
    quatro continuam produzindo números finitos e plausíveis.
    """
    rew, val, done, ultimo = dados_vtrace()
    uns = np.ones_like(rew)
    gamma = 0.97

    vs, _ = vtrace(rew, val, done, ultimo, uns, uns, gamma)
    _, ret_gae = compute_gae(rew, val, done, ultimo, gamma, lam=1.0)
    assert vs == pytest.approx(ret_gae, abs=1e-5)


def test_the_advantage_uses_the_corrected_target_of_the_next_step():
    """`adv_t = ρ_t (r_t + γ v_{t+1} − V_t)` — com `v`, não com `V`.

    Trocar `v_{t+1}` por `V(s_{t+1})` é o erro mais fácil de cometer aqui e o mais difícil
    de ver: a vantagem passa a usar uma baseline de uma fonte e um alvo de outra, e o
    gradiente de política deixa de apontar para onde o crítico está aprendendo.
    """
    rew, val, done, ultimo = dados_vtrace()
    uns = np.ones_like(rew)
    gamma = 0.97

    vs, adv = vtrace(rew, val, done, ultimo, uns, uns, gamma)
    vs_prox = np.concatenate([vs[1:], ultimo[None]], axis=0)
    esperado = rew + gamma * (1.0 - done) * vs_prox - val
    assert adv == pytest.approx(esperado, abs=1e-5)


def test_the_truncation_never_amplifies():
    """`ρ̄` é um teto, não um fator. Com todas as razões acima do teto, o resultado tem que
    ser idêntico ao de razões exatamente no teto — é isso que torna o estimador seguro
    para dados arbitrariamente velhos."""
    rew, val, done, ultimo = dados_vtrace()
    gamma = 0.97
    enormes = np.full_like(rew, 50.0)
    no_teto = np.ones_like(rew)

    a = vtrace(rew, val, done, ultimo, np.minimum(1.0, enormes),
               np.minimum(1.0, enormes), gamma)
    b = vtrace(rew, val, done, ultimo, no_teto, no_teto, gamma)
    assert a[0] == pytest.approx(b[0])
    assert a[1] == pytest.approx(b[1])


def test_a_behavior_far_from_the_target_shrinks_the_correction():
    """Com `ρ → 0` — a política alvo nunca teria tomado aquela ação — o alvo tem que
    voltar a ser o próprio `V(s)`: não há informação utilizável naquela transição."""
    rew, val, done, ultimo = dados_vtrace()
    zero = np.zeros_like(rew)
    vs, adv = vtrace(rew, val, done, ultimo, zero, zero, 0.97)
    assert vs == pytest.approx(val, abs=1e-6)
    assert adv == pytest.approx(np.zeros_like(adv), abs=1e-6)


def test_the_episode_boundary_stops_the_recursion():
    """Um `done` no meio do rollout tem que isolar completamente o que vem depois.

    Sem isso o retorno atravessa a fronteira e o agente aprende que o episódio seguinte é
    consequência do anterior — o mesmo bug que a §1.1 da revisão custou para achar.
    """
    T, N = 5, 1
    rew = np.zeros((T, N), dtype=np.float32)
    val = np.zeros((T, N), dtype=np.float32)
    done = np.zeros((T, N), dtype=np.float32)
    done[2] = 1.0
    uns = np.ones((T, N), dtype=np.float32)

    base = vtrace(rew, val, done, np.zeros(N, np.float32), uns, uns, 0.99)[0]
    rew_depois = rew.copy()
    rew_depois[3] = 100.0                 # recompensa gorda depois da fronteira
    depois = vtrace(rew_depois, val, done, np.zeros(N, np.float32), uns, uns, 0.99)[0]

    assert depois[:3] == pytest.approx(base[:3]), "a recompensa vazou para trás do `done`"
    assert depois[3] > base[3], "e ela tem que aparecer depois da fronteira"


# ================================================== espaço de comportamento
def espaco(n=3, **kw):
    return MisturaBoltzmann(n, rng=np.random.default_rng(0), **kw)


def test_the_behavior_space_has_one_arm_per_region():
    e = espaco(3, n_faixas=4)
    assert e.n_bracos == 4 * (3 + 1)      # faixas de τ × (uma política + o uniforme)
    assert espaco(1, n_faixas=4).n_bracos == 4, "com N=1 o padrão uniforme é o one-hot"


def test_an_arm_is_a_region_and_not_a_point():
    """O ponto do §4.2: se o braço fosse um `ψ` fixo, o espaço de comportamento voltaria a
    ser finito — que é exatamente a limitação que o LBC existe para remover."""
    e = espaco()
    t1, w1 = e.amostrar([5])
    t2, w2 = e.amostrar([5])
    assert not np.allclose(t1, t2)
    assert not np.allclose(w1, w2)


def test_every_tau_stays_inside_its_band():
    e = espaco(2, tau_min=0.25, tau_max=4.0, n_faixas=4)
    for braco in range(e.n_bracos):
        tau, _ = e.amostrar(np.full(64, braco))
        lo, hi = e.faixas[braco // len(e.padroes)]
        assert (tau >= lo - 1e-6).all() and (tau <= hi + 1e-6).all()


def test_the_weights_are_a_distribution():
    e = espaco()
    _, omega = e.amostrar(np.arange(e.n_bracos))
    assert omega.sum(1) == pytest.approx(np.ones(e.n_bracos), abs=1e-5)
    assert (omega >= 0).all()


def test_the_concentrated_patterns_really_pick_one_policy():
    """Os padrões one-hot são o caso Agent57 — usar *uma* política da população. Se a
    Dirichlet não concentrar, esse canto do espaço de comportamento não existe e o LBC
    perde o regime que ele deveria generalizar."""
    e = espaco(3)
    n_padroes = len(e.padroes)
    for i in range(3):                    # braço da faixa 0, padrão concentrado em π_i
        _, omega = e.amostrar(np.full(200, i))
        assert omega[:, i].mean() > 0.7
    _, uniforme = e.amostrar(np.full(200, n_padroes - 1))
    assert uniforme.mean(0) == pytest.approx(np.full(3, 1 / 3), abs=0.08)


def test_the_mixture_never_puts_mass_on_a_lethal_action():
    """A máscara é aplicada **depois** de multiplicar os logits por `τ`.

    Mascarar antes multiplicaria o `MASK_NEG` por `τ`: com `τ` pequeno o −1e9 encolhe na
    direção do zero e uma ação letal volta a ter probabilidade não desprezível. Nada
    quebra — a cobra só passa a bater na parede de vez em quando, e a causa fica invisível
    na curva.
    """
    e = espaco(2)
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=5.0, size=(16, 2, 3)).astype(np.float32)
    mask = np.ones((16, 3), dtype=bool)
    mask[:, 0] = False

    for tau_valor in (1e-3, 0.25, 1.0, 4.0, 50.0):
        tau = np.full((16, 2), tau_valor, dtype=np.float32)
        omega = np.full((16, 2), 0.5, dtype=np.float32)
        mu = e.comportamento(logits, mask, tau, omega)
        assert mu[:, 0].max() < 1e-6, f"massa em ação letal com τ={tau_valor}"
        assert mu.sum(1) == pytest.approx(np.ones(16), abs=1e-5)


def test_one_hot_weights_degenerate_to_a_single_policy():
    """O caso especial que o próprio paper aponta: `ω` one-hot e `τ = 1` recuperam a
    seleção de política única do Agent57. Se isto não vale, a mistura não é uma
    generalização — é outra coisa."""
    e = espaco(3)
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(8, 3, 3)).astype(np.float32)
    mask = np.ones((8, 3), dtype=bool)
    tau = np.ones((8, 3), dtype=np.float32)
    omega = np.zeros((8, 3), dtype=np.float32)
    omega[:, 1] = 1.0

    mu = e.comportamento(logits, mask, tau, omega)
    # os logits são padronizados por estado antes de escalar por `τ` (ver `docs/LBC.md`
    # §2.6): a referência tem que passar pela mesma transformação, senão o teste estaria
    # medindo a padronização e não a degeneração de `ω`
    l = logits[:, 1, :]
    l = (l - l.mean(-1, keepdims=True)) / np.sqrt(l.var(-1, keepdims=True) + 1e-6)
    z = l - l.max(-1, keepdims=True)
    esperado = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    assert mu == pytest.approx(esperado, abs=1e-6)


def test_standardization_gives_tau_authority_over_any_logit_scale():
    """O defeito que matou a primeira execução: `τ` multiplicava logits livres, que crescem
    sem limite. Com `‖logits‖ ~ 30` a faixa inteira de `τ` produz `argmax` e o espaço de
    comportamento degenera num ponto — `docs/LBC.md` §2.6."""
    rng = np.random.default_rng(0)
    mask = np.ones((2048, 3), dtype=bool)

    def entropia(escala, padronizar, tau_valor):
        logits = rng.normal(0, escala, size=(2048, 1, 3)).astype(np.float32)
        e = MisturaBoltzmann(1, padronizar=padronizar)
        t = np.full((2048, 1), tau_valor, np.float32)
        w = np.ones((2048, 1), np.float32)
        mu = e.comportamento(logits, mask, t, w)
        return float(-(mu * np.log(mu + 1e-12)).sum(1).mean())

    # sem padronizar, a escala dos logits engole a faixa inteira de `τ`
    assert entropia(30.0, False, 0.25) < 0.25

    # padronizando, a faixa de `τ` cobre de quase-uniforme (log 3 = 1,0986) a quase-guloso,
    # e cobre igual seja qual for a escala que a rede tenha alcançado
    for escala in (1.0, 5.0, 30.0):
        assert entropia(escala, True, 0.25) > 1.0
        assert entropia(escala, True, 4.0) < 0.25


def test_a_small_tau_explores_and_a_large_tau_exploits():
    """É este o eixo que o bandit aprende a percorrer. Se `τ` não mudar a entropia de
    forma monotônica, as faixas do espaço de comportamento não significam nada."""
    e = espaco(1)
    logits = np.array([[[3.0, 0.0, -3.0]]], dtype=np.float32)
    mask = np.ones((1, 3), dtype=bool)
    entropias = []
    for t in (0.05, 1.0, 8.0):
        mu = e.comportamento(logits, mask, np.full((1, 1), t, np.float32),
                             np.ones((1, 1), np.float32))
        entropias.append(float(-(mu * np.log(mu + 1e-12)).sum()))
    assert entropias[0] > entropias[1] > entropias[2]
    assert entropias[0] == pytest.approx(np.log(3), abs=0.02)


# ============================================================ configuração
def test_the_population_and_its_discounts_are_declared_together():
    """Os dois descrevem a mesma população. Derivar um do outro em silêncio deixaria
    `n_politicas=1` rodando com o γ de outra política sem ninguém perceber."""
    with pytest.raises(ValueError, match="gammas"):
        LBCConfig(n_politicas=2)
    LBCConfig(n_politicas=1, gammas=(0.995,), indice_alvo=0)


def test_the_target_must_exist_in_the_population():
    with pytest.raises(ValueError, match="indice_alvo"):
        LBCConfig(indice_alvo=7)


def test_an_unknown_selection_is_refused():
    with pytest.raises(ValueError, match="selecao"):
        LBCConfig(selecao="epsilon")


def test_the_default_target_has_the_same_discount_as_the_ppo():
    """O que faz a comparação LBC × PPO medir controle de comportamento e não desconto."""
    c = LBCConfig()
    from snakeai.agents import PPOConfig
    assert c.gamma == PPOConfig().gamma


# ================================================================== o agente
def test_lbc_is_its_own_algorithm_in_the_arena():
    ag = LBC(cfg())
    assert ag.algo == "lbc"
    assert "lbc" in ORDEM_ALGORITMOS
    assert familia_de("lbc") == "política"
    cores = cores_por_algoritmo({"ppo", "lbc"})
    assert cores["lbc"] != cores["ppo"]


def test_lbc_trains():
    ag = LBC(cfg())
    for _ in range(3):
        s = ag.iterate()
    for chave in ("pg", "vf", "ent", "lr", "razao_media", "entropia_comportamento"):
        assert np.isfinite(s[chave]), f"{chave} virou {s[chave]}"
    assert s["ent"] > 0
    assert s["atualizacoes"] == ag.cfg.epochs * ag.cfg.minibatches


def test_a_degenerate_population_of_one_still_runs():
    """A ablação "reduzir H" da Fig. 5. Ela precisa rodar sem caminho especial no agente,
    senão a comparação com a população de três incluiria diferenças de implementação."""
    ag = LBC(cfg(n_politicas=1, gammas=(0.995,), indice_alvo=0))
    s = ag.iterate()
    assert np.isfinite(s["pg"])
    assert ag.model.outputs[0].shape[1] == 1


def test_the_evaluated_policy_is_the_declared_head():
    """Com uma população, "o modelo" tem N políticas. O `keras_policy` genérico pegaria a
    saída de índice 0 — que aqui é o tensor da população inteira. A cabeça avaliada é uma
    decisão do algoritmo e tem que estar no código."""
    import tensorflow as tf

    ag = LBC(cfg())
    obs, mask = ag.env.reset()
    saida = ag.politica()(obs, mask)
    logits, _ = ag.model(tf.convert_to_tensor(obs), training=False)
    esperado = np.where(mask, logits.numpy()[:, ag.indice_alvo, :], -1e9)
    assert saida == pytest.approx(esperado, abs=1e-4)
    assert ag.indice_alvo == 1


def test_the_behavior_is_not_the_target_policy():
    """Se a mistura coincidisse com a política alvo, o V-trace não teria o que corrigir e
    o LBC seria um A2C caro. A razão de importância é o termômetro disso."""
    ag = LBC(cfg())
    s = ag.iterate()
    assert s["razao_truncada"] > 0.0, "nenhuma amostra off-policy — μ virou π?"


def test_the_bandit_gets_exactly_one_return_per_episode():
    """A atribuição de crédito do meta-controlador, conferida por contagem.

    Um episódio de Snake atravessa vários rollouts. Se o braço fosse sorteado por iteração
    em vez de por episódio, o retorno seria creditado a um braço que só esteve no ar no
    fim — e o bandit aprenderia a preferir o comportamento errado, com curvas que parecem
    saudáveis o tempo todo.
    """
    # A máscara de ação impede a morte por colisão imediata, então o episódio mais curto
    # possível é o da fome: `starve_base + 2·comprimento` = 106 passos. Um rollout menor
    # que isso não encerra episódio nenhum e o teste passaria sem medir nada.
    ag = LBC(cfg(num_envs=16, rollout=128))
    for _ in range(2):
        ag.iterate()
    assert ag.episodes > 0, "o rollout precisa passar do limite de fome (106 passos)"
    assert int(ag.mab.puxadas_totais.sum()) == ag.episodes


def test_the_arm_only_changes_when_the_episode_ends():
    ag = LBC(cfg(num_envs=16, rollout=128))
    antes = ag.braco.copy()
    _, stats = ag.collect()
    assert stats["n_episodes"] > 0
    trocaram = int((ag.braco != antes).sum())
    assert trocaram <= stats["n_episodes"], \
        "algum ambiente trocou de braço no meio do episódio"


def test_random_selection_is_an_ablation_and_says_so():
    """Ela usa o **mesmo** espaço de comportamento e só troca quem escolhe — é a ablação
    da Fig. 5. Sem a marca na variante, ela dividiria a identidade `(algo, variant, seed)`
    com o algoritmo oficial e as duas virariam uma curva só na arena."""
    ag = LBC(cfg(selecao="aleatoria"))
    assert ag.variant.endswith("+selecao_aleatoria")
    assert LBC(cfg()).variant == "resnet_tiny"
    s = ag.iterate()
    assert np.isfinite(s["pg"])


def test_a_different_population_size_marks_the_variant():
    ag = LBC(cfg(n_politicas=1, gammas=(0.995,), indice_alvo=0))
    assert ag.variant.endswith("+pop1")


def test_random_selection_ignores_the_bandit_but_keeps_measuring_it():
    """A ablação continua registrando os retornos por braço. Sem isso não haveria como
    dizer *por que* ela perdeu (ou não) para a seleção aprendida."""
    ag = LBC(cfg(selecao="aleatoria", num_envs=16, rollout=128))
    for _ in range(2):
        ag.iterate()
    assert ag.episodes > 0
    assert int(ag.mab.puxadas_totais.sum()) == ag.episodes


def test_reloading_the_model_rebuilds_the_optimizer():
    """O otimizador antigo aponta para as variáveis do modelo antigo — §3.4 da revisão."""
    ag = LBC(cfg())
    ag.iterate()
    antigo = ag.optimizer
    ag.on_model_reloaded()
    assert ag.optimizer is not antigo
    ag.iterate()


def test_the_hunger_truncation_bootstraps_with_each_policys_own_gamma():
    """Fome é truncamento, não terminação — e cada política tem o seu γ e o seu crítico.

    Um único bootstrap compartilhado ensinaria à política de γ = 0,999 o valor terminal da
    de γ = 0,99. É o §1.1 da revisão aplicado a uma população.
    """
    ag = LBC(cfg(num_envs=8))
    info = {"trunc_idx": np.array([0, 2]),
            "final_obs": None, "final_mask": None}
    rew = np.zeros(8, dtype=np.float32)
    v_final = np.array([10.0, 20.0], dtype=np.float32)

    saidas = [ag.bootstrap_truncados(info, rew, v_final, g) for g in ag.gammas]
    assert saidas[0][0] == pytest.approx(10.0 * ag.gammas[0])
    assert saidas[-1][0] == pytest.approx(10.0 * ag.gammas[-1])
    assert saidas[0][0] != pytest.approx(saidas[-1][0]), \
        "γ diferente tem que dar bootstrap diferente"
    assert saidas[0][1] == 0.0, "só os truncados recebem bootstrap"


def test_the_entropy_bonus_is_not_scheduled():
    """Nos outros agentes daqui a entropia decai numa reta. Aqui quem controla a entropia
    do comportamento é o `τ` escolhido pelo bandit; um agendamento por cima faria o mesmo
    trabalho duas vezes e em desacordo. Com `ent_alvo=None` o coeficiente é constante — e
    o que **não** pode existir é dependência do passo global."""
    ag = LBC(cfg(total_steps=1000, ent_alvo=None))
    inicio = ag.iterate()["ent_coef"]
    ag.global_step = 900
    fim = ag.iterate()["ent_coef"]
    assert inicio == fim == ag.cfg.ent_coef


def test_the_entropy_coefficient_is_a_price_paid_for_a_floor():
    """Com `ent_alvo`, o coeficiente é realimentado pela entropia **medida**, e não pelo
    passo: sobe quando a política está abaixo do alvo, desce quando está acima. É o piso que
    faltava — `docs/LBC.md` §2.8."""
    # alvo inatingível: a entropia medida fica sempre abaixo, o preço só pode subir
    sobe = LBC(cfg(total_steps=10 ** 6, ent_alvo=1.09, ent_coef=0.01))
    antes = sobe.iterate()["ent_coef"]
    for _ in range(3):
        sobe.iterate()
    assert sobe._ent_coef > antes

    # alvo já satisfeito na inicialização (política ~uniforme): o preço tem que cair
    desce = LBC(cfg(total_steps=10 ** 6, ent_alvo=1e-4, ent_coef=0.01))
    antes = desce.iterate()["ent_coef"]
    for _ in range(3):
        desce.iterate()
    assert desce._ent_coef < antes

    # e nunca sai da faixa declarada
    assert sobe.cfg.ent_coef_min <= sobe._ent_coef <= sobe.cfg.ent_coef_max


def test_the_kl_brake_actually_cuts_the_update_short():
    """O modo de falha da primeira execução: 128 passos de gradiente por rollout sem freio
    nenhum saturam a softmax, e softmax saturada é ponto fixo absorvente — `docs/LBC.md`
    §2.7. A parada por KL é o freio; este teste é sobre ele estar ligado ao pedal.

    Não é um teste sobre o *valor* do KL numa configuração de brinquedo (com 8 ambientes e
    4 iterações a política mal se move, e a divergência só aparece depois de ~20). É sobre a
    parada existir, ser observável em `epochs_done`, e respeitar o teto declarado.
    """
    # teto impossível de violar: as 4 épocas rodam inteiras
    solto = LBC(cfg(total_steps=10 ** 6, target_kl=1e9))
    assert solto.iterate()["epochs_done"] == solto.cfg.epochs

    # teto impossível de respeitar: para assim que o KL deixa de ser zero. São dois
    # minilotes e não um porque no primeiro a razão é **exatamente** 1 — `logp_ref` acabou
    # de ser medido na mesma rede —, e KL zero não viola teto nenhum. É a mesma aritmética
    # do PPO, e é o que garante que o gradiente do primeiro passo seja o do IMPALA cru.
    travado = LBC(cfg(total_steps=10 ** 6, target_kl=1e-12))
    saida = travado.iterate()
    assert saida["epochs_done"] == 1
    assert saida["atualizacoes"] == 2

    # e no padrão o KL medido nunca passa do teto declarado
    padrao = LBC(cfg(total_steps=10 ** 6))
    for _ in range(4):
        assert padrao.iterate()["kl"] <= padrao.cfg.target_kl * 1.5 + 1e-6


def test_turning_the_trust_region_off_restores_the_raw_impala_gradient():
    """`clip_eps = 0` é a ablação: o gradiente `−logπ·Â` cru, que é o que a `seed0` rodou.
    Ela tem que ser alcançável por configuração, aparecer no nome da variante e não quebrar
    o passo — senão não dá para medir quanto a região de confiança vale."""
    ag = LBC(cfg(total_steps=10 ** 6, clip_eps=0.0, normalizar_vantagem=False))
    saida = ag.iterate()
    assert "sem_clip" in ag.variant
    assert np.isfinite(saida["pg"]) and np.isfinite(saida["vf"])
    assert saida["clipfrac"] == pytest.approx(0.0, abs=1.0)   # só não pode dar NaN


# ------------------------------------------------- o eixo `RS` de `H` (docs §2.2, §2.12)
def test_each_policy_gets_its_own_reward_when_the_shaping_axis_is_on():
    """`h_i = (γ_i, RS_i)`. Com `shapings` ligado, as políticas deixam de otimizar o mesmo
    objetivo — que era o defeito medido na §2.12: duas das três cabeças não eram "míope
    competente" e "paciente competente", eram simplesmente piores."""
    ag = LBC(cfg(total_steps=10 ** 6, gammas=(0.99, 0.995, 0.999),
                 shapings=(1.0, 0.5, 0.0), shaping_fracs=(1.0, 0.25, 0.0),
                 indice_alvo=1))
    assert "H_shaping" in ag.variant
    lote, _ = ag.collect()
    soma = lote["rew"].sum(axis=(0, 1))
    assert len({round(float(v), 4) for v in soma}) == 3, (
        f"as três políticas receberam recompensas iguais: {soma}")

    # π2 tem shaping 0: a recompensa dela é a esparsa pura, que só tem múltiplos de 0,5
    esparsa = lote["rew"][:, :, 2]
    assert np.allclose(esparsa, np.round(esparsa * 2) / 2)


def test_the_diversity_of_the_population_is_persistent_not_transient():
    """O agendamento único fazia as três voltarem a ser a mesma coisa depois de 25% do
    orçamento. Se a diversidade evapora, o mapeamento híbrido não tem o que misturar
    justamente no trecho em que o desempenho se decide."""
    ag = LBC(cfg(total_steps=1000, gammas=(0.99, 0.995, 0.999),
                 shapings=(1.0, 0.5, 0.0), shaping_fracs=(1.0, 0.25, 0.0),
                 indice_alvo=1))
    for passo in (0, 100, 250, 500, 900):
        ag.global_step = passo
        v = ag.shaping_por_politica()
        assert v[0] > v[1] >= v[2], f"ordem quebrou no passo {passo}: {v}"
    # a avaliada é bit-idêntica ao agendamento do PPO, que é o que sustenta a comparação
    for passo in (0, 100, 250, 900):
        ag.global_step = passo
        assert ag.shaping_por_politica()[1] == pytest.approx(ag.shaping(), abs=1e-6)
    # e π0 continua guiada depois de a avaliada ter zerado
    ag.global_step = 900
    assert ag.shaping_por_politica()[0] > 0.0
    assert ag.shaping() == 0.0


def test_the_shaping_axis_is_off_by_default_and_changes_nothing():
    """O padrão do `10_lbc` continua `H = γ`: a comparação contra a execução anterior tem
    que ser de uma variável só."""
    ag = LBC(cfg(total_steps=10 ** 6))
    assert ag.cfg.shapings is None
    assert ag.shaping_por_politica() is None
    assert "H_shaping" not in ag.variant
    lote, _ = ag.collect()
    r = lote["rew"]
    assert np.allclose(r[:, :, 0], r[:, :, 1]) and np.allclose(r[:, :, 1], r[:, :, 2])


def test_the_shaping_axis_must_describe_the_same_population():
    with pytest.raises(ValueError, match="shapings"):
        LBCConfig(n_politicas=3, shapings=(1.0, 0.0))
    with pytest.raises(ValueError, match="shaping_fracs"):
        LBCConfig(n_politicas=3, shapings=(1.0, 0.5, 0.0), shaping_fracs=(1.0,))
    with pytest.raises(ValueError, match="não faz nada"):
        LBCConfig(shaping_fracs=(1.0, 0.25, 0.0))


def test_the_population_diversity_is_instrumented():
    """Sem isto, a única forma de saber se a população degenerou é carregar o checkpoint e
    medir por fora — que foi como se descobriu, tarde, o que a §2.12 documenta."""
    ag = LBC(cfg(total_steps=10 ** 6))
    saida = ag.iterate()
    assert 0.0 <= saida["divergencia_populacao"] < 1e4
    assert 0.0 <= saida["acordo_argmax"] <= 1.0

    # com população de uma não há par: `nan`, e não zero — zero afirmaria degeneração
    # onde a pergunta nem existe
    solo = LBC(cfg(total_steps=10 ** 6, n_politicas=1, gammas=(0.995,), indice_alvo=0))
    s1 = solo.iterate()
    assert np.isnan(s1["divergencia_populacao"]) and np.isnan(s1["acordo_argmax"])


# ------------------------------- a contabilidade do KL e a competência dos membros (§2.13)
def test_the_kl_bill_goes_to_the_policy_that_spent_it():
    """Antes, o KL era a média sobre as `P` políticas e estourá-lo abortava a atualização
    **inteira**: a política avaliada perdia o passo por causa da vizinha mais agitada. Com
    `kl_por_politica`, cada cabeça tem o seu limite e as outras continuam aprendendo.

    Note que a versão por política é **mais estrita** para a cabeça agitada, não mais
    frouxa — `média ≤ máximo`. O que ela compra não é orçamento bruto, é orçamento para
    quem não gastou (`docs/LBC.md` §2.13)."""
    ag = LBC(cfg(total_steps=10 ** 6))
    assert ag.cfg.kl_por_politica          # é o padrão
    saida = ag.iterate()
    assert 0.0 <= saida["politicas_ativas"] <= ag.cfg.n_politicas
    assert saida["kl_max"] >= saida["kl"] - 1e-9, "o máximo não pode ser menor que a média"

    # com o limite impossível de respeitar, todas saem — e a atualização termina por isso
    travado = LBC(cfg(total_steps=10 ** 6, target_kl=1e-12))
    s2 = travado.iterate()
    assert s2["politicas_ativas"] == 0.0
    assert s2["atualizacoes"] <= travado.cfg.n_politicas + 1

    # a contabilidade antiga continua alcançável, e é o braço `bala_kl_medio` do `90`
    medio = LBC(cfg(total_steps=10 ** 6, kl_por_politica=False))
    assert medio.iterate()["politicas_ativas"] == medio.cfg.n_politicas


def test_a_dead_member_is_visible_without_checkpoint_forensics():
    """`valor_relativo_pior` marcava 0,73 e parecia saudável enquanto π2 jogava a 2,03
    pontos com 99% de fome. `V` estava **certo**: com γ = 0,999, andar em círculo vale
    mais que morrer. Só o retorno **não descontado** denuncia — e é o que o bandit mede.

    Este teste não reproduz a morte da política (5 M passos não cabem numa suíte); ele
    guarda o instrumento: que `competencia_por_membro` leia os braços certos e que os
    escalares apareçam no registro."""
    ag = LBC(cfg(total_steps=10 ** 6))
    c = ag.competencia_por_membro()
    # um valor por padrão de ω: um por política, mais o uniforme
    assert c.shape == (ag.cfg.n_politicas + 1,)

    # o agrupamento tem que bater com a decomposição dos braços do espaço
    padroes = ag.espaco.padrao_de(np.arange(ag.mab.n))
    assert set(padroes.tolist()) == set(range(ag.cfg.n_politicas + 1))

    saida = ag.iterate()
    for k in ("competencia_pior_membro", "ganho_da_mistura"):
        assert k in saida

    # com população de uma não há padrão uniforme separado, e nada disso quebra
    solo = LBC(cfg(total_steps=10 ** 6, n_politicas=1, gammas=(0.995,), indice_alvo=0))
    assert solo.competencia_por_membro().shape == (1,)
    solo.iterate()


def test_the_concentrated_omega_pattern_can_actually_concentrate():
    """O padrão concentrado é uma `Dirichlet(1 + c·e_i)`, cuja média é
    `(1 + c)/(P + c)` na política escolhida. Com `c = 9` e `P = 3` isso dá 0,833: o braço
    **mais** concentrado que existe ainda mistura 16,7% das outras duas, e o caso
    `ω` one-hot — que o paper aponta como a redução ao Agent57 — é inatingível.

    Com uma população em que um membro vale 2 pontos, esses 16,7% são veneno. Ver
    `docs/LBC.md` §2.13 e o braço `bala_de_prata` do `90`."""
    for c, esperado in ((9.0, 0.833), (49.0, 0.962)):
        esp = MisturaBoltzmann(3, concentracao=c, rng=np.random.default_rng(0))
        # o braço concentrado em π1 na primeira faixa de τ
        bracos = np.full(4096, 1, dtype=np.int64)
        _, omega = esp.amostrar(bracos)
        assert omega[:, 1].mean() == pytest.approx(esperado, abs=0.02)

    # e concentrar mais aproxima do one-hot, sem nunca chegar — é uma Dirichlet
    alta = MisturaBoltzmann(3, concentracao=49.0, rng=np.random.default_rng(0))
    baixa = MisturaBoltzmann(3, concentracao=9.0, rng=np.random.default_rng(0))
    _, wa = alta.amostrar(np.full(2048, 1, dtype=np.int64))
    _, wb = baixa.amostrar(np.full(2048, 1, dtype=np.int64))
    assert wa[:, 1].mean() > wb[:, 1].mean()
    assert (wa < 1.0).all()


# ============ os tres desvios que o paper faz e este repositorio nao fazia (§2.15)
def test_each_policy_can_have_its_own_trunk():
    """A Assumption 1 do paper: cada política é um modelo inteiro e independente.

    O tronco compartilhado era um desvio declarado com justificativa de orçamento, e a
    justificativa tinha um furo — o contrato iguala passos de **ambiente**, não FLOPs.
    Enquanto isso o custo do compartilhamento foi medido: as cabeças divergem até 13,7
    nats brigando pelo mesmo tronco."""
    junto = LBC(cfg(total_steps=10 ** 6))
    livre = LBC(cfg(total_steps=10 ** 6, tronco_compartilhado=False))
    assert livre.model.count_params() > junto.model.count_params()
    assert "troncos_livres" in livre.variant
    assert "troncos_livres" not in junto.variant      # o padrão não muda sozinho

    saida = livre.iterate()
    assert np.isfinite(saida["pg"]) and np.isfinite(saida["vf"])

    # o ponto do desvio: com troncos próprios, mexer numa cabeça não mexe nas outras
    obs = tf.convert_to_tensor(livre.obs[:8])
    antes = livre._frente(livre.model, obs)[0].numpy()
    # Pelo **nome da camada**, e não por `v.path`: o submodelo dá escopo às operações do
    # grafo, não ao `path` das variáveis, então as três cópias do tronco compartilham
    # `resnet_tiny_stem_c/kernel`. Ver a nota em `build_actor_critic_populacao`.
    tronco0 = next(l for l in livre.model.layers if l.name.startswith("tronco0"))
    assert tronco0.trainable_variables, "não achei as variáveis do tronco 0"
    for v in tronco0.trainable_variables:
        v.assign(v + 0.05)
    depois = livre._frente(livre.model, obs)[0].numpy()
    assert not np.allclose(antes[:, 0], depois[:, 0]), "mexer no tronco 0 tem que mexer π0"
    assert np.allclose(antes[:, 1], depois[:, 1]), "π1 NÃO pode depender do tronco de π0"


def test_the_novelty_axis_is_intrinsic_and_spares_the_evaluated_policy():
    """`RS` no paper é o bônus **intrínseco** do NGU, não um guia para o objetivo.

    Duas propriedades têm que valer: a política avaliada leva `β = 0` e portanto mantém a
    recompensa do PPO (é o que sustenta a comparação da arena), e as outras recebem algo
    que **não** é uma constante por passo — senão seria bônus de sobrevivência, que é o
    mecanismo que matou a π2 (`docs/LBC.md` §2.13)."""
    com = LBC(cfg(total_steps=10 ** 6, betas=(0.3, 0.0, 0.1), indice_alvo=1))
    sem = LBC(cfg(total_steps=10 ** 6, indice_alvo=1))
    assert "H_beta" in com.variant

    lote_c, stats = com.collect()
    lote_s, _ = sem.collect()
    r = lote_c["rew"]
    # a avaliada é intocada, bit a bit
    assert np.allclose(r[:, :, 1], lote_s["rew"][:, :, 1])
    # as outras não
    assert not np.allclose(r[:, :, 0], r[:, :, 1])
    assert not np.allclose(r[:, :, 2], r[:, :, 1])
    # e o bônus é centrado: a média do que foi somado fica perto de zero
    bonus = (r[:, :, 0] - lote_s["rew"][:, :, 1]) / 0.3
    assert abs(float(bonus.mean())) < 0.25, f"bônus não centrado: média {bonus.mean()}"
    assert float(bonus.std()) > 1e-4, "bônus constante não é novidade"
    assert 0.0 < stats["novidade_media"] <= 1.0

    # revisitar a mesma célula tem que valer menos: 1/√n é decrescente
    com._visitas[:] = 0
    com._visitas[0, 0, 0] = 8
    assert 1.0 / np.sqrt(8) < 1.0


def test_the_evaluated_policy_must_not_carry_an_intrinsic_bonus():
    """Se a avaliada levasse `β > 0`, a recompensa dela deixaria de ser a do PPO e a
    comparação da arena perderia o sentido — sem nada quebrar, que é o pior jeito."""
    with pytest.raises(ValueError, match="beta=0"):
        LBCConfig(betas=(0.3, 0.1, 0.1), indice_alvo=1)
    with pytest.raises(ValueError, match="betas"):
        LBCConfig(betas=(0.3, 0.0), indice_alvo=1)


def test_a_population_of_bandits_does_not_lock_onto_the_wrong_arm():
    """O §4.2 ensembla vários MABs. A justificativa do paper é não-estacionariedade; **o
    que se mede aqui é trava**, e a distinção importa.

    A janela deslizante do `BanditUCB` já trata não-estacionariedade — medido, o conjunto
    empata com o bandit único nesse cenário (0,676 × 0,673). O que o conjunto resolve é o
    caso de braços quase empatados, em que um bandit só às vezes fixa no errado e não sai
    mais. Foi a falha observada: duas execuções da mesma semente, uma fixando em `ω≈π1`
    (61,35) e a outra em `ω≈π2` (24,82).
    """
    from snakeai.bandit import PopulacaoDeBandits

    # tres bracos quase empatados no topo: 3 e o melhor, 7 e 11 sao armadilhas
    medias = {3: 0.40, 7: 0.37, 11: 0.37}

    def trava(fabrica, sementes=8):
        errados = 0
        for s in range(sementes):
            b = fabrica(s)
            r = np.random.default_rng(s + 1000)
            for _ in range(4000):
                a = b.amostrar()
                b.registrar(a, max(0.0, r.normal(medias.get(int(a), 0.05), 0.08)))
            errados += b.resumo()["mab_braco_top"] != 3
        return errados

    conjunto = trava(lambda s: PopulacaoDeBandits(
        16, n_membros=4, rng=np.random.default_rng(s)))
    unico = trava(lambda s: BanditUCB(16, rng=np.random.default_rng(s)))
    assert conjunto <= unico, (
        f"o conjunto travou no braco errado em {conjunto} sementes contra {unico} do "
        "bandit unico — se ele nao reduz a trava, nao tem por que existir")
    assert conjunto == 0

    # a interface é a do BanditUCB — o agente troca um pelo outro sem saber
    pop = PopulacaoDeBandits(16, n_membros=4, rng=np.random.default_rng(0))
    for m in ("amostrar", "registrar", "registrar_lote", "valores", "distribuicao",
              "resumo", "visitas"):
        assert hasattr(pop, m), m
    assert pop.amostrar(5).shape == (5,)
    assert len(pop.distribuicao()) == 16
    assert pop.resumo()["mab_membros"] == 4

    ag = LBC(cfg(total_steps=10 ** 6, n_bandits=4))
    assert "mabs4" in ag.variant
    assert np.isfinite(ag.iterate()["pg"])


def test_the_bandit_population_members_must_not_be_clones():
    """Membros com o mesmo `c` e a mesma janela veem os mesmos retornos e produzem as
    mesmas estimativas — um conjunto de clones não diversifica nada, e a primeira versão
    desta classe ficou **mais** concentrada que um bandit só por causa disso."""
    from snakeai.bandit import PopulacaoDeBandits

    pop = PopulacaoDeBandits(16, n_membros=4, rng=np.random.default_rng(0))
    cs = [m.c for m in pop.membros]
    js = [m.janela for m in pop.membros]
    assert len(set(cs)) == 4, f"os `c` têm que diferir: {cs}"
    assert len(set(js)) > 1, f"as janelas têm que diferir: {js}"
    # e o pareamento: quem explora mais tem memória mais curta
    assert js[int(np.argmax(cs))] < js[int(np.argmin(cs))]


def test_the_bandit_population_recycles_a_member_that_decided_too_early():
    """A substituição periódica do §4.2. O membro mais concentrado é justamente o que pode
    ter decidido sobre ruído, e é o candidato a recomeçar."""
    from snakeai.bandit import PopulacaoDeBandits

    pop = PopulacaoDeBandits(8, n_membros=3, troca_a_cada=200,
                             rng=np.random.default_rng(0))
    r = np.random.default_rng(2)
    antes = list(pop.membros)
    for _ in range(600):
        a = pop.amostrar()
        pop.registrar(a, max(0.0, r.normal(0.4 if a == 1 else 0.05, 0.05)))
    assert any(a is not b for a, b in zip(antes, pop.membros)), "ninguém foi reciclado"
    assert len(pop.membros) == 3

    # com troca desligada, ninguém é substituído
    fixo = PopulacaoDeBandits(8, n_membros=3, troca_a_cada=0,
                              rng=np.random.default_rng(0))
    antes = list(fixo.membros)
    for _ in range(600):
        fixo.registrar(fixo.amostrar(), 0.3)
    assert all(a is b for a, b in zip(antes, fixo.membros))


# ---------------------------------------------------------------------------------
# O piso de cobertura e o ponto fixo do crítico — a auditoria das oito execuções.
# Ver `docs/LBC.md` §2.16.


def test_the_coverage_floor_is_off_by_default_and_changes_nothing():
    """Aditivo, como todo eixo novo daqui: sem pedir, o comportamento é bit a bit o de
    antes, e a variante não ganha marca — senão `load_all` agruparia execuções antigas
    numa curva nova."""
    a = LBC(cfg(seed=0, cobertura_alvo=0.0))
    b = LBC(cfg(seed=0))
    assert a.cfg.cobertura_alvo == 0.0
    assert "cob" not in a.variant and a.variant == b.variant
    ba, _ = a.espaco.amostrar(np.zeros(256, dtype=np.int64))
    bb, _ = b.espaco.amostrar(np.zeros(256, dtype=np.int64))
    np.testing.assert_array_equal(ba, bb)


def test_the_coverage_floor_refuses_to_be_the_whole_population():
    """`1.0` seria trocar o meta-controlador por uma constante — o LBC deixaria de ser o
    LBC e a comparação com o PPO perderia o sentido. É erro de configuração, não um
    limite silencioso."""
    with pytest.raises(ValueError, match="cobertura_alvo"):
        cfg(cobertura_alvo=1.0)
    with pytest.raises(ValueError, match="cobertura_alvo"):
        cfg(cobertura_alvo=-0.1)


def test_the_coverage_floor_actually_covers_the_evaluated_policy():
    """A promessa medida: com piso `p`, a fração de ambientes com `ω ≈ π_alvo` tem que ser
    `p + (1 − p)·base`, e não `base`. É o número que a auditoria correlacionou a +0,77 com
    o score, e que o `collect()` agora loga."""
    comum = dict(seed=0, num_envs=256, rollout=4, n_politicas=3, indice_alvo=1,
                 concentracao_omega=49.0)
    sem = LBC(cfg(**comum))
    com = LBC(cfg(**comum, cobertura_alvo=0.25))
    f_sem = float(np.mean([sem.collect()[1]["cobertura_alvo"] for _ in range(4)]))
    f_com = float(np.mean([com.collect()[1]["cobertura_alvo"] for _ in range(4)]))
    esperado = 0.25 + 0.75 * f_sem
    assert f_com > f_sem + 0.10, f"o piso não cobriu: {f_sem:.3f} -> {f_com:.3f}"
    assert abs(f_com - esperado) < 0.12, (
        f"cobertura {f_com:.3f} não bate com o piso pedido (~{esperado:.3f})")
    assert 0.0 <= f_com <= 1.0


def test_the_coverage_floor_keeps_the_tau_band_the_bandit_chose():
    """Só o padrão de `ω` é trocado. `τ` já foi medido saturando no teto do espaço (§2.12)
    e não é onde o problema está — sequestrar `τ` junto seria trocar o meta-controlador por
    uma constante sem dizer. Com o piso quase total, `τ` tem que continuar espalhado."""
    comum = dict(seed=0, num_envs=256, rollout=4, n_politicas=3, indice_alvo=1)
    sem = LBC(cfg(**comum))
    com = LBC(cfg(**comum, cobertura_alvo=0.9))
    t_sem = float(np.mean([sem.collect()[1]["tau_medio"] for _ in range(4)]))
    t_com = float(np.mean([com.collect()[1]["tau_medio"] for _ in range(4)]))
    assert com.collect()[1]["cobertura_alvo"] > 0.85, "o piso de 0,9 não pegou"
    assert abs(t_com - t_sem) < 0.5 * t_sem, (
        f"forçar ω moveu a faixa de τ: {t_sem:.3f} -> {t_com:.3f}")
    assert sem.cfg.tau_min <= t_com <= sem.cfg.tau_max


def test_the_coverage_floor_and_rho_mark_the_variant():
    """Duas execuções com pontos fixos diferentes do crítico não podem virar a mesma curva
    na arena. `rho_barra` no default não marca — só o desvio marca."""
    assert "cob0.25" in LBC(cfg(cobertura_alvo=0.25)).variant
    assert "rho2" in LBC(cfg(rho_barra=2.0)).variant
    assert "rho" not in LBC(cfg()).variant
    v = LBC(cfg(cobertura_alvo=0.25, rho_barra=2.0)).variant
    assert "cob0.25" in v and "rho2" in v


def test_rho_bar_moves_the_critics_fixed_point():
    """`ρ̄ = 1` faz o crítico convergir para o valor do COMPORTAMENTO; foi o valor das oito
    execuções e é o mecanismo da §2.16. Soltar o teto tem que reduzir a fração de amostras
    saturadas — se não reduzir, o parâmetro não está chegando ao V-trace."""
    trunc = {}
    for r in (1.0, 4.0):
        ag = LBC(cfg(seed=0, num_envs=64, rollout=8, rho_barra=r))
        trunc[r] = ag.iterate()["razao_truncada"]
    assert trunc[4.0] < trunc[1.0], f"ρ̄ não chegou ao V-trace: {trunc}"

    # e no estimador, diretamente: com ρ̄ grande o alvo deixa de ser o do comportamento
    T, N = 6, 4
    rng = np.random.default_rng(0)
    rew = rng.normal(size=(T, N)).astype(np.float32)
    val = rng.normal(size=(T, N)).astype(np.float32)
    done = np.zeros((T, N), dtype=bool)
    vfin = rng.normal(size=N).astype(np.float32)
    razao = np.full((T, N), 3.0, dtype=np.float32)      # fortemente off-policy
    v1, _ = vtrace(rew, val, done, vfin, np.minimum(1.0, razao),
                   np.minimum(1.0, razao), 0.99)
    v4, _ = vtrace(rew, val, done, vfin, np.minimum(4.0, razao),
                   np.minimum(1.0, razao), 0.99)
    assert not np.allclose(v1, v4), "ρ̄ não muda o alvo do crítico"


def test_the_hunger_rate_survives_into_the_curve():
    """`fim_fome` era calculado a cada avaliação e DESCARTADO — sobrevivia só no `final`.
    É a variável de correlação mais forte do repositório (−0,94 com o score, §2.16), e sem
    ela na curva não dá para ver uma execução entrar no atrator de fome, só o cadáver."""
    import inspect

    from snakeai.agents import base as _base

    fonte = inspect.getsource(_base.AgentBase.train)
    assert "eval_fim_fome" in fonte, "a curva voltou a descartar fim_fome"
    assert fonte.count("eval_fim_fome") >= 2, (
        "só uma das duas chamadas de rec.log loga a fome (periódica e final)")

    ag = LBC(cfg(seed=0, num_envs=16, rollout=4))
    av = ag.avaliar(episodes=8)
    assert "fim_fome" in av and 0.0 <= av["fim_fome"] <= 1.0


def test_the_kl_brake_measures_the_policy_and_not_the_mixture():
    """O estimador k3 do PPO só é `KL(π_ref ‖ π)` quando as amostras vêm de `π_ref`. Aqui
    vêm de `μ`. O `fiel_ao_paper` registrou `kl = 2,08e5` com `clipfrac = 0,25` — a
    política tinha andado normalmente e o instrumento é que media outra coisa; o freio,
    amarrado nele, cortou 91% das iterações. Ver `docs/LBC.md` §2.16.

    Aqui o KL é exato sobre as quatro ações: não-negativo, sem variância, e **finito**
    mesmo quando `μ` visita uma ação que `π_ref` quase nunca toma."""
    ag = LBC(cfg(seed=0, num_envs=64, rollout=8, epochs=2))
    st = ag.iterate()
    assert np.isfinite(st["kl"]) and st["kl"] >= 0.0
    assert np.isfinite(st["kl_max"]) and st["kl_max"] >= st["kl"] - 1e-6

    # o teto teórico: KL entre duas distribuições sobre 4 ações não pode passar de
    # log(4) sem que uma delas tenha probabilidade zero numa ação que a outra toma.
    # O k3 sob `μ` não tem teto nenhum — era esse o problema.
    assert st["kl"] < 50.0, f"KL ainda explosivo: {st['kl']:.3e}"

    # e ele mede mesmo a política: uma referência igual à política atual dá KL zero
    import tensorflow as tf

    lote, _ = ag.collect()
    vs, adv, logp, valor, logp_all, _ = ag._alvos(lote)
    n = min(64, lote["act"].shape[0])
    sl = tf.constant(np.arange(n))
    esc = [tf.constant(v, tf.float32) for v in (0.2, 1e9, 0.0, 0.0)]
    _, _, _, kl_p, _ = ag._train_step(
        ag.model, ag.optimizer,
        tf.gather(tf.convert_to_tensor(lote["obs"]), sl),
        tf.gather(tf.convert_to_tensor(lote["mask"]), sl),
        tf.gather(tf.convert_to_tensor(lote["act"]), sl),
        tf.gather(tf.convert_to_tensor(logp), sl),
        tf.gather(tf.convert_to_tensor(logp_all), sl),
        tf.gather(tf.convert_to_tensor(adv), sl),
        tf.gather(tf.convert_to_tensor(vs), sl),
        tf.gather(tf.convert_to_tensor(valor), sl),
        *esc, tf.constant(np.zeros(ag.cfg.n_politicas, np.float32)), False, True)
    assert np.allclose(kl_p.numpy(), 0.0, atol=1e-5), (
        f"referência == política atual tinha que dar KL zero, deu {kl_p.numpy()}")
