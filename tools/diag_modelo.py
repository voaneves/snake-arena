"""O modelo aprendido do MuZero é fiel o bastante para a árvore andar em cima dele?

A pergunta, e por que ela vem antes de qualquer hiperparâmetro
--------------------------------------------------------------
A busca do MuZero é a **mesma** do AlphaZero — `snakeai/search/mcts.py`, o mesmo objeto.
Só muda o que a árvore percorre: `DinamicaReal` (o `VecSnake`, exato) vira
`DinamicaAprendida` (a rede `g`). Então toda diferença de qualidade entre as duas buscas é
atribuível à fidelidade de `g`, e a mais nada. Ajustar `c_puct`, `num_simulations` ou o
ruído de Dirichlet numa árvore que anda sobre um modelo infiel é arrumar a mobília.

As curvas gravadas já dizem que há um problema, e de graça — `train_score_mean` é o score
da **busca** durante a coleta e `eval_score_mean` é o da rede pura:

===============  ==========  ==========  =========  =========  =========
execução          1,0 M       2,0 M       3,0 M      4,0 M      5,0 M
===============  ==========  ==========  =========  =========  =========
AlphaZero (real)  **+24,6**   **+21,5**   **+16,0**  **+12,3**  **+11,3**
MuZero (`g`)      **−3,2**    **−5,1**    +26,7      +11,2      +8,8
===============  ==========  ==========  =========  =========  =========

O AlphaZero tem melhoria de política desde o primeiro ponto — a busca sobre o simulador
exato já é melhor que uma rede aleatória. O MuZero passa os **dois primeiros milhões de
passos com a busca pior que o próprio prior**: nesse regime o alvo `π_t` que ele destila é
pior que a saída que a rede já dava, e o treino empurra o aluno na direção errada. Isto é o
que a Figura S3(C) do paper chama de *policy improvement*, medido aqui com o sinal trocado.

O que este script mede
----------------------
Três tabelas, nenhuma delas dependente de uma execução de 5 M:

1. ``fidelidade`` — o erro de `g` **por profundidade** `k`. A árvore com 24–32 simulações
   chega a ~6 plies (medido em `docs/diag_busca.json`), e o treino desenrola `K = 5`: a
   Figura S3(B) do paper mostra exatamente essa relação, com a profundidade mediana
   cruzando `K` em torno de 25–50 simulações. Se o erro explode em `k = 2`, uma árvore de
   6 plies é ficção e nenhum orçamento de busca conserta.

2. ``morte`` — o teste de 1 ply que decide tudo, e que não existe em Atari. Em Snake a
   ação letal é a informação dominante, e a `DinamicaAprendida` **não prevê terminação**
   (é o MuZero do paper: o modelo aprende que morrer rende `−1` e segue rolando). A
   pergunta operacional é mais fraca e mais justa: `g` ao menos **ordena** a ação que mata
   abaixo das que não matam? Se ordena, a árvore consegue evitá-la mesmo sem saber que o
   jogo acabou. Se não ordena, a busca escolhe morrer com mais convicção quanto mais
   simulações receber.

3. ``busca`` — a Figura S3(C) deste repositório: score em função de `num_simulations`,
   com a rede pura como linha de base, mais a profundidade que a árvore de fato usa. É a
   forma direta de "a busca melhora o prior?", e é o número que decide se vale gastar as
   ~6,8 h por semente.

Nada aqui muda o algoritmo: é instrumento, não conserto. Ver `docs/BUSCA_DEGENERADA.md` e
a §2.31 da revisão.

Uso::

    python tools/diag_modelo.py                      # bancada curta, as três tabelas
    python tools/diag_modelo.py --passos 200000      # modelo mais maduro
    python tools/diag_modelo.py --de runs/muzero/unroll5/seed0   # de uma execução gravada
    python tools/diag_modelo.py --tabelas fidelidade,morte
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from snakeai.agents import MuZero, MuZeroConfig            # noqa: E402
from snakeai.env.vec_snake import N_ACTIONS, VecSnake      # noqa: E402
from snakeai.eval import evaluate                          # noqa: E402
from snakeai.search import MCTS, DinamicaAprendida         # noqa: E402

#: Orçamentos de busca da tabela 3. O 1 não é busca — é a raiz expandida e mais nada, e
#: existe para ancorar a coluna: qualquer ganho acima dele é o que a árvore comprou.
ORCAMENTOS = (1, 4, 8, 16, 24, 32, 64)


def agente_de_bancada(passos, semente=0, rede="resnet_tiny"):
    """Um MuZero pequeno, treinado o suficiente para `g` sair do ruído."""
    cfg = MuZeroConfig(net=rede, num_envs=32, rollout=8, unroll=5,
                       num_simulations=16, batch_size=128, memory_size=20_000,
                       total_steps=passos, eval_every_steps=10 ** 9,
                       log_every_steps=10 ** 9, salvar_gif=False,
                       salvar_grafico=False, seed=semente)
    ag = MuZero(cfg)
    passos_por_iter = cfg.num_envs * cfg.rollout
    n = max(1, passos // passos_por_iter)
    for i in range(n):
        ag.iterate()
        if (i + 1) % max(1, n // 10) == 0:
            print(f"    bancada {ag.global_step:>8,}/{passos:,} passos", flush=True)
    return ag


def agente_de_execucao(pasta, tag="last"):
    """Reconstrói o agente de uma execução gravada, com o config **dela**."""
    import dataclasses

    with open(os.path.join(pasta, "history.json"), encoding="utf-8") as f:
        rec = json.load(f)
    if rec["algo"] != "muzero":
        raise SystemExit(f"{pasta} é {rec['algo']}, não muzero")
    campos = {c.name for c in dataclasses.fields(MuZeroConfig)}
    salvo = {k: v for k, v in rec["config"].items() if k in campos}
    salvo.update(ckpt_dir=os.path.join(pasta, "modelos"),
                 runs_dir=os.path.join(pasta, "_tmp"))
    ag = MuZero(MuZeroConfig(**salvo))
    npz = os.path.join(pasta, "modelos", f"{tag}.npz")
    if not os.path.exists(npz):
        raise SystemExit(
            f"não achei {npz}. As execuções gravadas antes do conserto de "
            "`MuZero.modelos_extra` não trazem `g` — ele só existiu em `ckpt_dir` e "
            "morreu com a sessão de treino. Rode sem `--de` para usar a bancada.")
    with np.load(npz) as dados:
        for nome, m in ag.modelos_extra().items():
            for i, v in enumerate(m.weights):
                if f"{nome}/{i}" in dados:
                    v.assign(dados[f"{nome}/{i}"])
    ag.on_model_reloaded()
    return ag


# --------------------------------------------------------------- 1. fidelidade
def tabela_fidelidade(ag, profundidade=8, n_envs=64, passos=60):
    """Erro de `g` em função da profundidade do desenrolar.

    O laço joga com a **política pura** (não com a busca: queremos medir o modelo, não a
    interação dele com a árvore), guarda a fita de observações e ações, e depois compara
    o estado imaginado `g^k(h(o_t))` com o estado real `h(o_{t+k})` — que é o que a árvore
    *deveria* estar visitando.

    Só janelas em que a cobra sobreviveu os `k` passos entram: onde o episódio termina, a
    fita real acaba e a comparação deixa de existir. Isso torna a tabela **otimista** de
    propósito — ela mede a fidelidade no caso fácil, e mesmo assim o erro cresce.
    """
    cfg = ag.cfg
    env = VecSnake(n_envs, cfg.board_size, rng=np.random.default_rng(11))
    obs, mask = env.reset()
    politica = ag.politica()

    fita_obs, fita_act, fita_rew, fita_vivo = [], [], [], []
    for _ in range(passos):
        logits = politica(obs, mask)
        acoes = np.argmax(logits, axis=1).astype(np.int32)
        fita_obs.append(obs.copy())
        fita_act.append(acoes.copy())
        obs, mask, rew, done, _ = env.step(acoes)
        fita_rew.append(np.asarray(rew, dtype=np.float32))
        fita_vivo.append(~np.asarray(done, dtype=bool))
    fita_obs.append(obs.copy())

    linhas = []
    K = profundidade
    for k in range(1, K + 1):
        err_r, err_v, kl, acordo, n = [], [], [], [], 0
        for t in range(len(fita_act) - k):
            # sobreviveu os k passos inteiros? senão a fita real não corresponde
            vivo = np.ones(n_envs, dtype=bool)
            for j in range(k):
                vivo &= fita_vivo[t + j]
            if not vivo.any():
                continue
            # o lote inteiro é processado com forma constante — recortar por `vivo` aqui
            # faria a `tf.function` retraçar a cada passo. O recorte vem depois.
            s_im = ag._representacao(fita_obs[t]).numpy()
            r_prev = np.zeros(n_envs, dtype=np.float32)
            for j in range(k):
                s_im, r_prev, _fim = ag._passo_dinamica(s_im, fita_act[t + j])
            p_imag, v_imag = ag._predicao(s_im)
            p_real, v_real = ag._predicao(ag._representacao(fita_obs[t + k]).numpy())
            p_imag, v_imag = p_imag.numpy()[vivo], v_imag.numpy()[vivo]
            p_real, v_real = p_real.numpy()[vivo], v_real.numpy()[vivo]

            err_r.append(np.abs(r_prev[vivo] - fita_rew[t + k - 1][vivo]))
            err_v.append(np.abs(v_imag - v_real))
            kl.append((p_real * (np.log(p_real + 1e-9) - np.log(p_imag + 1e-9))).sum(1))
            acordo.append(p_imag.argmax(1) == p_real.argmax(1))
            n += int(vivo.sum())
        if not n:
            break
        linhas.append({
            "k": k,
            "n": int(n),
            "erro_recompensa": round(float(np.concatenate(err_r).mean()), 4),
            "erro_valor": round(float(np.concatenate(err_v).mean()), 4),
            "kl_politica": round(float(np.concatenate(kl).mean()), 4),
            "acordo_argmax": round(float(np.concatenate(acordo).mean()), 4),
        })
    return linhas


# -------------------------------------------------------------------- 2. morte
def tabela_morte(ag, n_envs=256, passos=120):
    """`g` ordena a ação letal **abaixo** das que não matam?

    Contrafactual de 1 ply: em cada posição em que exatamente uma ou duas das três ações
    matam (`VecSnake._raw_mask`), pergunta-se a `g` a recompensa prevista para **cada**
    ação a partir do mesmo estado oculto, e compara-se a ordem com a verdade do
    simulador.

    Três números, e o terceiro é o que importa para a árvore:

    * ``r_letal`` / ``r_segura`` — a recompensa média prevista para cada classe. O alvo
      real é `−1` contra `0` ou `+1`;
    * ``margem`` — `r_segura − r_letal`. É a separação que o PUCT tem para trabalhar;
    * ``acerto`` — a fração de posições em que **toda** ação letal recebe previsão
      estritamente menor que **toda** ação segura. Abaixo de ~0,5 a árvore está
      escolhendo a morte por sorteio, e mais simulações pioram o resultado em vez de
      melhorá-lo, porque concentram visitas numa ordem errada.
    """
    cfg = ag.cfg
    env = VecSnake(n_envs, cfg.board_size, rng=np.random.default_rng(23))
    obs, mask = env.reset()
    politica = ag.politica()

    r_letal, r_segura, acertos, n = [], [], [], 0
    for _ in range(passos):
        crua = env._raw_mask()                       # True = não mata
        interessante = crua.any(1) & ~crua.all(1)    # tem pelo menos uma de cada
        if interessante.any():
            idx = np.nonzero(interessante)[0]
            s = ag._representacao(obs[idx]).numpy()
            prev = np.zeros((len(idx), N_ACTIONS), dtype=np.float32)
            for a in range(N_ACTIONS):
                _, r, _fim = ag._passo_dinamica(s, np.full(len(idx), a, dtype=np.int32))
                prev[:, a] = r
            segura = crua[idx]
            for i in range(len(idx)):
                ls = prev[i][~segura[i]]
                ss = prev[i][segura[i]]
                r_letal.append(ls.mean())
                r_segura.append(ss.mean())
                acertos.append(bool(ls.max() < ss.min()))
            n += len(idx)
        logits = politica(obs, mask)
        obs, mask, _r, _d, _i = env.step(np.argmax(logits, axis=1).astype(np.int32))

    if not n:
        return {"n": 0}
    rl, rs = float(np.mean(r_letal)), float(np.mean(r_segura))
    return {"n": int(n), "r_letal": round(rl, 4), "r_segura": round(rs, 4),
            "margem": round(rs - rl, 4), "acerto": round(float(np.mean(acertos)), 4)}


# -------------------------------------------------------------------- 3. busca
def _profundidade(no, d=0):
    if not no.filhos:
        return d
    return max((_profundidade(f, d + 1) for f in no.filhos.values() if f.expandido),
               default=d)


def _profundidade_pv(raiz):
    d, no = 0, raiz
    while no.filhos:
        f = max(no.filhos.values(), key=lambda x: x.visitas)
        if not f.expandido or f.visitas == 0:
            break
        no, d = f, d + 1
    return d


def tabela_busca(ag, orcamentos=ORCAMENTOS, episodios=40, n_envs=32, teto_s=600):
    """Score em função de `num_simulations`, com a rede pura como linha de base.

    A profundidade sai de um envoltório em `MCTS.run` na **classe**, e não numa instância:
    `avaliar_com_busca` constrói a própria árvore lá dentro, de propósito (a busca da
    avaliação não é a da coleta — não tem ruído de Dirichlet). Envolver a classe é o único
    jeito de medir a árvore que a avaliação de fato usou.
    """
    cfg = ag.cfg
    pura, _ = evaluate(ag.politica(), board_size=cfg.board_size, episodes=episodios,
                       num_envs=n_envs, greedy=True, seed=123)
    linhas = [{"sims": 0, "score": round(float(pura["score_mean"]), 3),
               "cheio": round(float(pura.get("win_rate") or 0.0), 4),
               "fome": round(float(pura.get("fim_fome") or 0.0), 4),
               "prof_arvore": None, "prof_pv": None, "completo": True,
               "nota": "rede pura, sem busca — a linha de base"}]

    original = MCTS.run
    for sims in orcamentos:
        profs, pvs = [], []

        def run_medido(self, *args, _orig=original, _p=profs, _v=pvs, **kw):
            saida = _orig(self, *args, **kw)
            for r in getattr(self, "_ultimas_raizes", ()) or ():
                _p.append(_profundidade(r))
                _v.append(_profundidade_pv(r))
            return saida

        MCTS.run = run_medido
        try:
            st = ag.avaliar_com_busca(episodes=episodios, num_simulations=sims,
                                      num_envs=n_envs, max_segundos=teto_s)
        finally:
            MCTS.run = original
        linhas.append({
            "sims": sims,
            "score": round(float(st["score_mean"]), 3),
            "cheio": round(float(st.get("win_rate") or 0.0), 4),
            "fome": round(float(st.get("fim_fome") or 0.0), 4),
            "prof_arvore": round(float(np.mean(profs)), 2) if profs else None,
            "prof_pv": round(float(np.mean(pvs)), 2) if pvs else None,
            "completo": bool(st.get("completo", True)),
        })
    return linhas


# --------------------------------------------------------------- 4. cobertura
def tabela_cobertura(n_envs=256, passos=600, semente=5):
    """Quantas transições letais `g` chega a **ver** no treino, contra quantas a árvore
    **pergunta**.

    É a medição que não depende de quão treinado o modelo está, e por isso é a que
    sustenta a conclusão. Duas distribuições, e elas não são a mesma:

    * o que o treino guarda — a coleta amostra da política de visitas **já mascarada**
      (`VecSnake.action_mask` barra a ação que mata no próximo passo, e isso vale para
      todos os agentes, é contrato de ambiente). Então a fita que treina `g` quase não
      contém transição fatal;
    * o que a árvore pergunta — abaixo da raiz a `DinamicaAprendida` **não tem máscara**
      (`usa_mascara = False`), de propósito e como no paper: num estado latente não existe
      "ação ilegal". Logo a busca consulta `g` sobre exatamente as transições que ele nunca
      viu, e o PUCT ainda a empurra para lá, porque são as de prior baixo.

    O `AlphaZero` é imune por construção: `DinamicaReal.usa_mascara = True`, e o ramo letal
    nem chega a ser criado.
    """
    env = VecSnake(n_envs, 10, rng=np.random.default_rng(semente))
    obs, mask = env.reset()
    rng = np.random.default_rng(semente + 2)
    letais = tomadas = total = becos = 0
    for _ in range(passos):
        crua = env._raw_mask()                    # True = não mata no próximo passo
        letais += int((~crua).sum())
        becos += int((~crua.any(1)).sum())
        p = mask / mask.sum(1, keepdims=True)
        acoes = np.array([rng.choice(N_ACTIONS, p=p[i]) for i in range(env.n)],
                         dtype=np.int32)
        tomadas += int((~crua[np.arange(env.n), acoes]).sum())
        total += env.n
        obs, mask, _r, _d, _i = env.step(acoes)
    pares = total * N_ACTIONS
    return {
        "pares_estado_acao": int(pares),
        "pares_letais": int(letais),
        #: a fatia do espaço que a árvore percorre sem máscara
        "frac_pares_letais": round(letais / pares, 5),
        "transicoes_coletadas": int(total),
        "coletadas_letais": int(tomadas),
        #: a fatia que o treino de `g` de fato contém
        "frac_coletadas_letais": round(tomadas / total, 6),
        #: toda transição letal coletada vem daqui: a máscara libera as três quando as
        #: três matam, e é o único caminho pelo qual uma morte entra na fita
        "becos_sem_saida": int(becos),
        "razao_pergunta_treino": round((letais / pares) / max(tomadas / total, 1e-9), 1),
    }


TABELAS = {"fidelidade": None, "morte": None, "busca": None, "cobertura": None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--passos", type=int, default=60_000,
                   help="passos de ambiente do treino de bancada")
    p.add_argument("--de", default=None,
                   help="pasta de uma execução gravada, em vez da bancada")
    p.add_argument("--modelo", default="last", choices=("last", "best"))
    p.add_argument("--tabelas", default=",".join(TABELAS),
                   help="quais medir, separadas por vírgula")
    p.add_argument("--episodios", type=int, default=40,
                   help="episódios por orçamento na tabela `busca`")
    p.add_argument("--profundidade", type=int, default=8,
                   help="até que k medir a fidelidade")
    p.add_argument("--destino", default=os.path.join(RAIZ, "docs", "diag_modelo.json"))
    a = p.parse_args(argv)

    quais = [t.strip() for t in a.tabelas.split(",") if t.strip()]
    desconhecidas = [t for t in quais if t not in TABELAS]
    if desconhecidas:
        raise SystemExit(f"tabela desconhecida: {desconhecidas}. Use {list(TABELAS)}.")

    if a.de:
        print(f"carregando {a.de} ({a.modelo})", flush=True)
        ag = agente_de_execucao(a.de, a.modelo)
        origem = {"execucao": a.de, "checkpoint": a.modelo}
    else:
        print(f"treinando a bancada por {a.passos:,} passos", flush=True)
        ag = agente_de_bancada(a.passos)
        origem = {"bancada": True, "passos": ag.global_step, "net": ag.cfg.net,
                  "unroll": ag.cfg.unroll}

    saida = {"origem": origem}

    if "fidelidade" in quais:
        print("\n[1] fidelidade de `g` por profundidade", flush=True)
        linhas = tabela_fidelidade(ag, profundidade=a.profundidade)
        saida["fidelidade"] = linhas
        print(f"  {'k':>2} {'erro_r':>8} {'erro_v':>8} {'KL(pi)':>8} {'argmax':>8} {'n':>8}")
        for l in linhas:
            print(f"  {l['k']:>2} {l['erro_recompensa']:>8.3f} {l['erro_valor']:>8.3f} "
                  f"{l['kl_politica']:>8.3f} {l['acordo_argmax']:>7.1%} {l['n']:>8,}")

    if "morte" in quais:
        print("\n[2] `g` ordena a ação letal abaixo da segura?", flush=True)
        m = tabela_morte(ag)
        saida["morte"] = m
        if m.get("n"):
            print(f"  posições medidas: {m['n']:,}")
            print(f"  recompensa prevista — letal {m['r_letal']:+.3f} · "
                  f"segura {m['r_segura']:+.3f} · margem {m['margem']:+.3f}")
            print(f"  acerto de ordenação: {m['acerto']:.1%}   "
                  f"(o alvo real é margem +1,00 e acerto 100%)")

    if "cobertura" in quais:
        print("\n[4] o treino de `g` cobre o que a árvore pergunta?", flush=True)
        c = tabela_cobertura()
        saida["cobertura"] = c
        print(f"  pares (estado, ação) letais no espaço: {c['frac_pares_letais']:.2%}"
              f"   ← o que a árvore consulta abaixo da raiz")
        print(f"  transições letais na fita de treino:   "
              f"{c['frac_coletadas_letais']:.3%}   ← o que `g` vê")
        print(f"  razão pergunta/treino: {c['razao_pergunta_treino']:.0f}×"
              f"   ·   e {c['becos_sem_saida']} das coletadas são beco sem saída")

    if "busca" in quais:
        print("\n[3] a busca melhora o prior?", flush=True)
        linhas = tabela_busca(ag, episodios=a.episodios)
        saida["busca"] = linhas
        base = linhas[0]["score"]
        print(f"  {'sims':>5} {'score':>7} {'ganho':>7} {'cheio':>7} "
              f"{'prof':>6} {'prof_pv':>8}")
        for l in linhas:
            rot = "pura" if l["sims"] == 0 else str(l["sims"])
            pa = "—" if l["prof_arvore"] is None else f"{l['prof_arvore']:.2f}"
            pv = "—" if l["prof_pv"] is None else f"{l['prof_pv']:.2f}"
            print(f"  {rot:>5} {l['score']:>7.2f} {l['score'] - base:>+7.2f} "
                  f"{l['cheio']:>6.1%} {pa:>6} {pv:>8}")

    with open(a.destino, "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=1, ensure_ascii=False)
    print("\ngravado em", a.destino)


if __name__ == "__main__":
    main()
