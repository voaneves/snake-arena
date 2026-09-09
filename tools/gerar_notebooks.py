"""Gera os notebooks do Colab — autocontidos, a partir do pacote.

O acordo que este script implementa
-----------------------------------
O único arquivo que vai para o Colab é o `.ipynb`. Ele precisa abrir e rodar do zero, sem
`git clone`, sem `pip install` do repositório, sem nada. Ao mesmo tempo, o ambiente e o
protocolo de avaliação precisam ser **byte a byte idênticos** em todos os notebooks — senão
as curvas voltam a ser incomparáveis, que é exatamente como os treze notebooks do
`colab-rl` acabaram.

A solução é não escolher: **o pacote é a fonte, o notebook é gerado**. Este script injeta o
código-fonte dos módulos dentro de cada notebook, entre marcadores. Se alguém editar a
cópia dentro do notebook, `tests/test_notebooks.py` quebra e diz qual arquivo divergiu.

Cópia idêntica por construção, não por disciplina.

Uso::

    python tools/gerar_notebooks.py            # gera todos
    python tools/gerar_notebooks.py --check    # só verifica se estão em dia
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

MARCA_INICIO = "# ==== GERADO A PARTIR DO PACOTE — NÃO EDITE AQUI ===="
MARCA_FIM = "# ==== FIM DO CÓDIGO GERADO ===="

#: Módulos comuns a todos os notebooks, em ordem de dependência. São o que **precisa** ser
#: idêntico: o ambiente, a régua de avaliação e o registro.
NUCLEO = [
    "snakeai/plataforma.py",
    "snakeai/env/vec_snake.py",
    "snakeai/otimizadores.py",
    "snakeai/eval.py",
    "snakeai/record.py",
    "snakeai/env/render.py",
    "snakeai/export.py",
    "snakeai/plot.py",
    "snakeai/nets/resnet.py",
    "snakeai/nets/nfnet.py",
    "snakeai/nets/classic.py",
    "snakeai/nets/heads.py",
    "snakeai/nets/registry.py",
    "snakeai/agents/base.py",
]

#: Os braços da ablação do AlphaZero (`93`). Ficam aqui, e não no notebook, porque a
#: lista de nomes precisa virar o `@param` e o dicionário precisa virar código — as duas
#: coisas saem da mesma fonte para não divergirem.
ENSAIO_MD = """## Ensaio — 2 minutos antes de queimar 8 horas

Um treino de 5 M passos com busca custa ~8 h de T4. Descobrir na hora 6 que a cabeça de
valor divergiu, ou que o alvo saiu `NaN`, é o pior jeito possível de gastar esse tempo.

Esta célula roda **40 iterações** da configuração escolhida e imprime o que precisa
estar são antes de valer a pena continuar. O que olhar:

| sinal | saudável | o que significa se sair errado |
|---|---|---|
| `perda_pi`, `perda_v`, `valor_raiz` | finitos, `perda_pi` abaixo de `ln 3 = 1,099` e caindo | `NaN`/`inf` = pare; `perda_pi` colada em 1,099 = o alvo não está ensinando nada |
| `entropia_alvo` | **acima de 0,3** | perto de zero é rótulo duro: a destilação joga fora a distribuição de visitas, que é justamente o que ela deveria aprender (ver o braço `alvo_cru`) |
| `visitas_no_argmax` | entre ~0,4 e ~0,9 | colado em 1,00 é a busca degenerada — todos os rollouts no mesmo filho (ver `docs/BUSCA_DEGENERADA.md`) |
| `‖∇v‖/‖∇π‖` no tronco | idealmente abaixo de ~10× | dezenas ou centenas = o tronco está sendo otimizado para o valor e a política não anda |
| `fome` | não colado em 100% | 100% de fome com score 0 é a cobra andando em círculo |

Ela **não** valida a configuração. São 40 iterações — ~20 mil passos de ambiente, 0,4% do
orçamento — num `resnet_tiny` com 32 ambientes, para caber em dois minutos. Herda do `cfg`
tudo que define o comportamento (`fpu`, `q_normalizado`, `valor_symlog`, `vf_coef`, temperatura,
`epochs_por_iter`, `num_simulations`) e troca só o tamanho. Serve para pegar o que é
catastrófico e independente de arquitetura: `NaN`, valor explodindo, busca degenerada, alvo
duro. Nada aqui é gravado em `runs/`, e o agente do ensaio é descartado antes do treino
começar.
"""

ENSAIO_CODE = '''import numpy as np, tensorflow as tf

_cfg_ensaio = {**asdict(cfg)}
for _k in ("ckpt_dir", "runs_dir"):
    _cfg_ensaio.pop(_k, None)
_cfg_ensaio.update(net="resnet_tiny", num_envs=32, rollout=16, batch_size=256,
                   memory_size=20_000, total_steps=10**9, eval_every_steps=10**9,
                   log_every_steps=10**9, salvar_gif=False, salvar_grafico=False,
                   ckpt_dir="/tmp/ensaio_az", runs_dir="/tmp/ensaio_az")
_ens = AlphaZero(AlphaZeroConfig(**_cfg_ensaio))

print(f"{'iter':>5} {'busca':>7} {'perda_pi':>9} {'perda_v':>9} {'v_raiz':>8} "
      f"{'ent_alvo':>9} {'argmax':>7} {'fome':>6}")
for _i in range(1, 41):
    _st = _ens.iterate()
    if _i % 10:
        continue
    _n = _ens._cheio
    _pi = _ens._buf_pi[:_n]
    _ent = float(np.mean(-(_pi * np.log(np.maximum(_pi, 1e-12))).sum(1) / np.log(3)))
    _r = _ens.resumo_janela()
    print(f"{_i:>5} {(_st.get('train_score_mean') or 0):>7.2f} "
          f"{_st.get('perda_pi', float('nan')):>9.4f} {_st.get('perda_v', float('nan')):>9.4f} "
          f"{_st.get('valor_raiz', float('nan')):>8.3f} {_ent:>9.3f} "
          f"{float(_pi.max(1).mean()):>7.3f} {_r.get('frac_fome', float('nan')):>6.1%}")

# a razão entre os gradientes NO TRONCO — ver docs/BUSCA_DEGENERADA.md e
# tools/diag_balanco_perdas.py
_tronco = [v for v in _ens.model.trainable_variables
           if not v.path.startswith(("logits", "value", "pi_", "v_"))]
_idx = np.arange(min(256, _ens._cheio))
_obs = tf.convert_to_tensor(_ens._buf_obs[_idx]); _mk = tf.convert_to_tensor(_ens._buf_mask[_idx])
_pa = tf.convert_to_tensor(_ens._buf_pi[_idx]); _z = tf.convert_to_tensor(_ens._buf_z[_idx])
with tf.GradientTape(persistent=True) as _fita:
    _lg, _v = _ens.model(_obs, training=True)
    _v = tf.squeeze(_v, -1)
    _lg = tf.where(_mk, _lg, tf.fill(tf.shape(_lg), MASK_NEG))
    _lpi = -tf.reduce_mean(tf.reduce_sum(_pa * tf.nn.log_softmax(_lg), -1))
    # com o `vf_coef` embutido: é a perda que o otimizador de fato aplica, e sem ele a
    # razão sai 4x maior num braço que usa vf_coef=0,25 — acusando justamente o problema
    # que a configuração já corrigiu
    _lv = cfg.vf_coef * tf.reduce_mean(
        tf.square(_v - (_ens._symlog(_z) if cfg.valor_symlog else _z)))
_gp = float(tf.linalg.global_norm([g for g in _fita.gradient(_lpi, _tronco) if g is not None]))
_gv = float(tf.linalg.global_norm([g for g in _fita.gradient(_lv, _tronco) if g is not None]))
del _fita

_razao = _gv / max(_gp, 1e-9)
_pi_fim = _ens._buf_pi[:_ens._cheio]
_ent_fim = float(np.mean(-(_pi_fim * np.log(np.maximum(_pi_fim, 1e-12))).sum(1) / np.log(3)))
_argmax_fim = float(_pi_fim.max(1).mean())

print()
print(f"|grad_v|/|grad_pi| no tronco: {_razao:.1f}x   "
      f"(ja com vf_coef={cfg.vf_coef}; |z| medio "
      f"{float(np.abs(_ens._buf_z[:_ens._cheio]).mean()):.2f})")

# --- avisos: sinais fracos, que dependem do braço. Não interrompem.
for _cond, _aviso in (
    (_razao > 40, f"o tronco está {_razao:.0f}x mais otimizado para o valor que para a "
                  "política — esperado no `controle`, suspeito com `valor_symlog`"),
    (_ent_fim < 0.3, f"entropia do alvo em {_ent_fim:.3f}: a destilação está aprendendo "
                     "rótulo duro em vez da distribuição de visitas (ver `alvo_cru`)"),
    (_argmax_fim > 0.97, f"{_argmax_fim:.3f} das visitas no argmax: busca degenerada, "
                         "todos os rollouts no mesmo filho (ver docs/BUSCA_DEGENERADA.md)"),
    (_ent_fim > 0.95, f"entropia do alvo em {_ent_fim:.3f}: a busca está quase uniforme e "
                      "o alvo também não ensina nada — a degeneração pelo outro lado"),
    (_argmax_fim < 0.40, f"{_argmax_fim:.3f} das visitas no argmax (acaso = 0,333): a "
                         "busca não está concentrando em lugar nenhum"),
):
    if _cond:
        print("  AVISO:", _aviso)

# --- parada dura: com `Run all`, isto é o que impede 8 horas de treino em cima de um NaN.
_ruins = [_k for _k in ("perda_pi", "perda_v", "valor_raiz")
          if not np.isfinite(_st.get(_k, np.nan))]
if _ruins or not np.isfinite(_ens._buf_z[:_ens._cheio]).all():
    raise RuntimeError(
        f"ensaio reprovado: {_ruins or 'alvo de valor'} não é finito. O treino NÃO vai "
        "começar. Rode o braço `controle` para saber se o problema é da configuração ou "
        "do ambiente, e veja docs/BUSCA_DEGENERADA.md.")

print("ensaio aprovado — perdas, valor e alvo finitos. Pode seguir para o treino.")
del _ens'''


BUSCA_MD = """## Veredito com busca — a coluna separada do contrato

A curva oficial mede a **rede pura**, greedy, sem nenhuma ajuda. É o que torna as curvas
comparáveis: a busca gasta `num_simulations` avaliações de rede e outros tantos passos de
simulador **por jogada**, contra 1 avaliação do PPO. Somar as duas no mesmo eixo diria "o
AlphaZero ganha do PPO" quando o que aconteceu foi gastar 32× mais computação na hora de
decidir — a mesma razão que manda o filtro de flood-fill para uma coluna própria.

Reportar, no entanto, é obrigação. Um agente que existe para buscar, avaliado só sem
buscar, é meia medição — e a busca é o que você levaria para jogar de verdade, já que em
Snake o simulador está disponível na hora de agir. Então: coluna separada, não coluna
proibida.

O protocolo é o mesmo do contrato — 1.000 episódios, greedy (argmax das visitas), semente
123 — e a busca roda com a **mesma** configuração do treino (`fpu`, `q_normalizado`,
`desempate`, `c_puct`, `gamma`). Dois orçamentos, para mostrar a curva computação ×
qualidade: quanto do resultado vem da rede e quanto vem do lookahead.

**Custo, e por que ele te pega de surpresa.** O laço roda até cada ambiente fechar a cota,
e **um agente bom faz episódios longos** — no AlphaZero de 5 M eles passam de 900 passos.
Com 64 ambientes são ~16 episódios cada, ou seja ~15 mil passos de ambiente, cada um
custando `num_simulations + 1` avaliações de rede. No MuZero é o dobro disso, porque cada
simulação chama `g` **e** `f`, e a árvore nunca poda nós terminais (o modelo aprendido não
prevê fim de episódio). Uma medição de 1.000 episódios com 32 simulações passa de uma hora,
e é exatamente esse o motivo de a primeira tentativa nesta célula ter sido cancelada.

Por isso ela vem com `MINUTOS_MAX`. Ao estourar, o que deu tempo de medir volta marcado
`completo=False` — o mesmo campo que o `validate()` usa para recusar avaliação parcial, de
modo que o número serve para você olhar e **não entra na arena por engano**. O progresso é
impresso a cada 30 s, com estimativa do que falta.

**Comece pequeno se for só olhar.** `EPISODIOS = 200` e **um** orçamento dão a ordem de
grandeza em poucos minutos. Subir `EPISODIOS` é o lever que importa; `AMBIENTES` mais alto
melhora o aproveitamento da GPU mas encarece o laço de árvore em Python na mesma proporção,
então costuma ser quase neutro.

**Mas o padrão é 1.000, porque é o que entra na arena.** O resultado vai para o campo
`busca` do registro — irmão de `final` e `melhor`, não um canto de `meta` —, e a coluna
*com busca* da tabela só aceita entradas com os 1.000 episódios do contrato e
`completo=True`. Uma medição de 200 episódios tem erro padrão ~2,2× o da oficial; uma que
estourou `MINUTOS_MAX` é uma amostra enviesada para episódios **curtos**, que são
justamente os ruins. As duas ficam gravadas e marcadas — o registro guarda o que você
mediu, a arena publica só o que cumpre a régua.
"""

BUSCA_CODE = '''import time

import numpy as np

# O contrato pede 1000. Menos que isso mede e grava, mas nao entra na arena: a coluna
# `com busca` da tabela so aceita o protocolo inteiro. 200/20min da a ordem de grandeza.
EPISODIOS_DO_CONTRATO = 1000
EPISODIOS = 1000              # @param {type:"integer"}
MINUTOS_MAX = 120             # @param {type:"integer"}
ORCAMENTOS = [cfg.sims_avaliacao]   # @param
AMBIENTES = 64                # @param {type:"integer"}
AVALIAR_MELHOR = False        # @param {type:"boolean"}

if not hasattr(agente, "avaliar_com_busca"):
    raise RuntimeError("este agente não busca na hora de agir — a coluna não se aplica")

# reaproveita o `resultado` da célula anterior: sem busca é barato, mas o filtro de
# flood-fill é laço Python e é a parte cara da avaliação
_base = globals().get("resultado")
if _base is None:
    _base = verdict(agente.politica(), episodes=EPISODIOS, com_filtro=False)
_tabela = {**_base, "linhas": list(_base["linhas"])}
_pura = _tabela["linhas"][1]["score_mean"]
_medidas = {}


def _mede_com_busca(_ag, modelo_nome):
    for _i, _sims in enumerate(ORCAMENTOS):
        _t0 = time.time()
        print(f"  {modelo_nome} · {_sims} sims ({EPISODIOS} episódios, teto "
              f"{MINUTOS_MAX} min)...", flush=True)
        _st = _ag.avaliar_com_busca(episodes=EPISODIOS, num_simulations=_sims,
                                    num_envs=AMBIENTES, max_segundos=MINUTOS_MAX * 60,
                                    verbose=True)
        _dt = time.time() - _t0
        # `checkpoint` e `num_simulations` viajam DENTRO da entrada: sem eles o
        # número não é interpretável, e ler a chave para descobrir de onde veio é um
        # contrato implícito que quebra na primeira vez que alguém renomeia a chave
        _st = {**_st, "checkpoint": modelo_nome}
        _medidas[f"{modelo_nome}_sims{_sims}"] = _st
        _rotulo = f"agente + busca ({_sims} sims)"
        if modelo_nome != "last":
            _rotulo += f" · {modelo_nome}"
        if not _st["completo"]:
            _rotulo += " ⚠ parcial"
        _tabela["linhas"].append({"regime": _rotulo, **_st})
        print(f"    score {_st['score_mean']:.2f} · cheio {_st['win_rate']:.1%} · "
              f"{_st['episodes']} episódios · {_dt / 60:.1f} min"
              + ("" if _st["completo"] else "  ⚠ TEMPO ESGOTADO: amostra parcial, "
                                            "`completo=False`, fora da arena"), flush=True)
        if _i == 0 and len(ORCAMENTOS) > 1:
            _resto = sum(ORCAMENTOS[1:]) / max(ORCAMENTOS[0], 1) * _dt
            print(f"     (os orçamentos restantes devem levar ~{_resto / 60:.0f} min)",
                  flush=True)


print(f"rede pura (a curva oficial): {_pura:.2f}   ·   piso {_tabela['piso']:.2f}")
print(f"medindo com busca, {EPISODIOS} episódios por orçamento...", flush=True)
_mede_com_busca(agente, "last")

if AVALIAR_MELHOR:
    # **Não** troque `agente.model` para medir o `best`, que é o que a célula do veredito
    # faz. Ali funciona porque `politica()` lê o atributo a cada chamada, em eager. Aqui a
    # busca passa por uma `tf.function` cujo traço **já capturou as variáveis** do modelo
    # atual: a troca seria silenciosamente ignorada e você mediria o `last` outra vez. No
    # MuZero é ainda mais silencioso — `model` é uma property com setter vazio. Um agente
    # novo tem o cache de traço vazio, e é a única forma honesta de medir o outro
    # checkpoint com busca.
    _ag_best = type(agente)(cfg)
    if _ag_best.retomar("best"):
        _mede_com_busca(_ag_best, "best")
    else:
        print("  sem checkpoint `best` — pulando")

print()
print(format_verdict(_tabela))
print()
for _nome, _st in _medidas.items():
    _s = _st["score_mean"]
    _linha = f"{_nome:>16}: busca {_s:>6.2f}  ·  rede pura {_pura:>6.2f}"
    # as razões só significam alguma coisa longe do zero; cedo no treino ambas são ~0 e
    # dividir uma pela outra imprime um número de sete dígitos que não quer dizer nada
    if _pura <= 0.5 or _s <= 0.5:
        _linha += "  ·  (razões omitidas: alguma das duas ainda está perto de zero)"
    elif _s > _pura:
        _linha += f"  ·  {_s / _pura:.2f}x  ·  a rede captura {_pura / _s:.0%} da busca"
    else:
        _linha += f"  ·  {_s / _pura:.2f}x  ·  a rede está À FRENTE da busca aqui"
    print(_linha)

# `busca` é campo de primeira classe do registro desde o schema 2 — irmão de `final` e
# `melhor`, e não um canto de `meta`. A diferença não é organizacional: o que mora em
# `meta` não passa por `validate()`, e isto **é um resultado**.
registro.record.busca = {**(registro.record.busca or {}), **_medidas}
_oficiais = [k for k, v in _medidas.items()
             if v.get("episodes") == EPISODIOS_DO_CONTRATO and v.get("completo")]
print()
print("gravado em `busca` de", registro.save())
if _oficiais:
    print(f"entram na arena: {', '.join(_oficiais)}")
else:
    print(f"NENHUMA entrada entra na arena — o contrato pede {EPISODIOS_DO_CONTRATO} "
          "episodios completos. O que foi medido fica gravado e marcado como espiada.")'''


ENSAIO_MZ_MD = """## Ensaio — 2 minutos antes de queimar 7 horas

Um treino de 5 M passos do MuZero custou **6,8 h** na execução `unroll5/seed0`. Esta célula
roda **40 iterações** da configuração escolhida, num `resnet_tiny` com 32 ambientes, e
imprime o que precisa estar são antes de valer a pena continuar.

O que olhar aqui é diferente do ensaio do AlphaZero, porque o modo de falha medido é
diferente:

| sinal | saudável | o que significa se sair errado |
|---|---|---|
| `frac_pi_0` | **~46% com `normaliza_unroll`, ~1/(K+1) sem** | é a fatia da perda de política que pertence ao passo 0 — o único que a métrica oficial mede. É o número que este notebook existe para mexer; se o braço escolhido liga o peso e ele continua em 1/(K+1), a chave não chegou no config |
| `perda_pi_0` | caindo, abaixo de `ln 3 = 1,099` | colada em 1,099 é o passo 0 não aprendendo nada da busca |
| `perda_r` | caindo para perto de zero | é a única âncora do estado oculto no mundo; se não cai, a dinâmica está inventando física |
| `perda_v` | finita e caindo | em `symlog`; o MCTS lê o valor na escala real |
| `v_busca` | positivo e crescendo devagar | é o que a árvore soma no backup |
| `fome` | não colado em 100% | 100% de fome com score 0 é a cobra andando em círculo |

Ela **não** valida a configuração — são ~20 mil passos de ambiente, 0,4% do orçamento, numa
rede menor. Serve para pegar o que é catastrófico e independente de arquitetura: `NaN`,
perda explodindo, âncora de recompensa morta, e a chave do braço não tendo efeito. Nada
aqui é gravado em `runs/`, e o agente do ensaio é descartado antes do treino começar.
"""

ENSAIO_MZ_CODE = '''import numpy as np

_cfg_ensaio = {**asdict(cfg)}
for _k in ("ckpt_dir", "runs_dir"):
    _cfg_ensaio.pop(_k, None)
_cfg_ensaio.update(net="resnet_tiny", num_envs=32, rollout=16, batch_size=256,
                   memory_size=20_000, total_steps=10**9, eval_every_steps=10**9,
                   log_every_steps=10**9, salvar_gif=False, salvar_grafico=False,
                   ckpt_dir="/tmp/ensaio_mz", runs_dir="/tmp/ensaio_mz")
_ens = MuZero(MuZeroConfig(**_cfg_ensaio))

_alvo = 1.0 / (cfg.unroll + 1)
print(f"unroll={cfg.unroll}  normaliza_unroll={cfg.normaliza_unroll}  "
      f"-> frac_pi_0 esperada: {'~46%' if cfg.normaliza_unroll else f'~{_alvo:.1%}'}")
print(f"{'iter':>5} {'busca':>7} {'perda_pi':>9} {'perda_pi_0':>11} {'frac_pi_0':>10} "
      f"{'perda_v':>8} {'perda_r':>8} {'v_busca':>8} {'fome':>6}")
_nan = float("nan")
for _i in range(1, 41):
    _st = _ens.iterate()
    if _i % 10:
        continue
    _r = _ens.resumo_janela()
    print(f"{_i:>5} {(_st.get('train_score_mean') or 0):>7.2f} "
          f"{_st.get('perda_pi', _nan):>9.4f} {_st.get('perda_pi_0', _nan):>11.4f} "
          f"{_st.get('frac_pi_0', _nan):>9.1%} {_st.get('perda_v', _nan):>8.4f} "
          f"{_st.get('perda_r', _nan):>8.4f} {_st.get('valor_busca', _nan):>8.3f} "
          f"{_r.get('frac_fome', _nan):>6.1%}")

_f = _st.get("frac_pi_0", _nan)
_esperado = 0.46 if cfg.normaliza_unroll else _alvo
print()
if abs(_f - _esperado) > 0.12:
    print(f"ATENCAO: frac_pi_0={_f:.1%} longe do esperado ({_esperado:.1%}). "
          "Confira se a chave do braco chegou no cfg.")
else:
    print(f"frac_pi_0={_f:.1%} bate com o esperado ({_esperado:.1%}).")

del _ens
'''


BRACOS_ABLACAO = [
    # os três mecanismos, um removido por vez — é a pergunta científica, em 3 execuções
    "sem_conserto_da_busca", "sem_conserto_do_tronco", "sem_conserto_do_alvo",
    "sem_correcoes",
    # o mesmo, botão a botão, para quem quiser atribuir dentro de um mecanismo
    "sem_fpu", "sem_q_normalizado", "sem_symlog", "vf_1", "sem_alvo_cru",
    "sem_temp_por_lance", "gradiente_1x", "sem_lr_decai", "dirichlet_05",
    "sem_desempate", "sem_bootstrap_janela",
    # o que a literatura sugere e **não** entrou no padrão
    "busca64", "gamma_995",
]

#: O braço pré-selecionado. Aqui não existe "só rodar": o agente oficial é o
#: `06_alphazero`, e este notebook é o menu de ablações. Vem em `sem_conserto_da_busca`
#: porque é a hipótese com o maior efeito esperado — a busca saiu de score 25 para 94,8
#: entre a execução sem consertos e a com.
BRACO_PADRAO = "sem_conserto_da_busca"

_PRE_CFG_ABLACAO = """BRACOS = {
    # ------------------------------------------ os tres mecanismos, um de cada vez
    # Cada um destes remove um conserto INTEIRO do padrao. Tres execucoes respondem
    # "qual dos tres mecanismos carregava o resultado", que e a pergunta que importa.
    # Comparar contra `06_alphazero` na MESMA semente.

    # §2.27 - o PUCT dava Q=0 a filho nao visitado; com valor positivo a busca so
    # confirmava o que a rede ja achava, em vez de discordar
    "sem_conserto_da_busca":  {"fpu": "zero", "q_normalizado": False},

    # §2.28 - o alvo de valor nao normalizado dominava o tronco compartilhado
    "sem_conserto_do_tronco": {"valor_symlog": False, "vf_coef": 1.0},

    # §2.29 - a temperatura transformava o alvo de politica em rotulo duro
    "sem_conserto_do_alvo":   {"temp_alvo": 0.0, "temp_passos": 0},

    # tudo desligado: o agente de antes. Ja existe na arena como
    # `alphazero/sims32_sem_correcoes/seed0` (10,62). Rode de novo so se quiser o
    # controle sob o codigo atual, com a assinatura atual.
    "sem_correcoes": {"fpu": "zero", "q_normalizado": False, "valor_symlog": False,
                      "vf_coef": 1.0, "epochs_por_iter": 1, "lr_final": 0.0,
                      "temp_alvo": 0.0, "temp_passos": 0, "dirichlet_alpha": 0.5,
                      "desempate": "ordem", "bootstrap_fim_janela": False},

    # ------------------------------------------------------- botao a botao, dentro
    "sem_fpu":              {"fpu": "zero"},
    "sem_q_normalizado":    {"q_normalizado": False},
    "sem_symlog":           {"valor_symlog": False},
    "vf_1":                 {"vf_coef": 1.0},
    "sem_alvo_cru":         {"temp_alvo": 0.0},
    "sem_temp_por_lance":   {"temp_passos": 0},
    "gradiente_1x":         {"epochs_por_iter": 1},
    "sem_lr_decai":         {"lr_final": 0.0},
    "dirichlet_05":         {"dirichlet_alpha": 0.5},
    "sem_desempate":        {"desempate": "ordem"},
    "sem_bootstrap_janela": {"bootstrap_fim_janela": False},

    # ------------------------- o que a literatura sugere e nao entrou no padrao
    # `busca64` DOBRA o tempo de parede (~16 h em vez de ~8 h por semente) e a medicao
    # diz que compra ~1,3 plies de profundidade, nao horizonte.
    "busca64":   {"num_simulations": 64, "sims_avaliacao": 64},
    "gamma_995": {"gamma": 0.995},
}
print(f"braco: {BRACO}  (o padrao e o 06_alphazero; aqui se remove uma coisa dele)")
for _k, _v in sorted(BRACOS[BRACO].items()):
    print(f"   {_k} = {_v!r}")

"""


# ---------------------------------------------------------------------------------
# MuZero — §2.31. Aqui a inversão do `93` não vale: o padrão do `07` **não** é a
# resposta, é o que produziu a oscilação. Estes braços **acrescentam** coisas.
# ---------------------------------------------------------------------------------
BRACOS_MUZERO = [
    # a hipótese principal e as suas variações
    "normaliza_unroll", "unroll10_normalizado", "unroll2_normalizado",
    # o regime de reúso: sair dele de graça, ou ficar nele com alvo fresco
    "reuso_do_paper", "reanalise_25", "reanalise_80", "reanalise_80_sims12",
    "normaliza_e_reanalise",
    # o que o Apêndice F e o Apêndice D mandam e o repositório não fazia
    "categorico", "transformacao_h", "categorico_h", "temp_de_treino", "priorizado",
    # o valor — este **contra** o paper
    "coef_valor_1",
    # a frescura do alvo
    "memoria_200k", "memoria_20k",
    # o que o instinto sugere, e que a aritmética diz ir para o lado errado
    "unroll10",
    # o que a literatura sugere quando o resultado oscila
    "sims32",
    # as duas colunas publicadas, inteiras, e a atribuição peça a peça
    "apendice_h", "apendice_g",
    "h_sem_rede_alvo", "h_sem_reanalise", "h_sem_per", "h_sem_n5", "h_sem_normaliza",
    # o Apêndice F por cima do H — a cabeça que consegue representar "morri"
    "apendice_h_f", "hf_symlog", "hf_121",
    # fora do paper: a cabeça de terminação, e a cobertura que a faz funcionar
    "cont", "cont_sem_mascara", "apendice_h_cont", "apendice_h_cont_temp",
    "apendice_h_f_cont",
    # controle e soma
    "controle", "tudo",
]

#: `apendice_h_cont_temp` é o braço a rodar, e a escolha sai da autópsia do
#: `apendice_h_cont`, que **rodou e colapsou** — 6,39 contra os 69,73 do `apendice_h`.
#:
#: O colapso não desmente a cabeça de terminação; ela fez exatamente o que prometia.
#: Medido no checkpoint de 5 M:
#:
#: ===============================  ==================  ==================
#:                                   `apendice_h`        `apendice_h_cont`
#: ===============================  ==================  ==================
#: P(fim | ação letal)               —                   **0,9998**
#: P(fim | ação segura)              —                   0,0002
#: ordena letal abaixo de segura     25,1%               **100%**
#: corr(Q imaginado, Q real)         **0,084**           **0,964**
#: margem vista / margem real        0,11 / 14,38        5,20 / 6,32
#: ganho da busca sobre o prior      −5,2                **+6,9**
#: ===============================  ==================  ==================
#:
#: A correlação do Q da árvore com o Q verdadeiro subiu **11×**, e a busca virou operador
#: de melhoria de política pela primeira vez neste algoritmo — positiva em todos os pontos
#: medidos, contra negativa em todos os do `apendice_h`.
#:
#: **O que quebrou foi o objetivo, não o instrumento.** As causas de fim das duas execuções
#: são espelhadas: `apendice_h` morre 99,4% por colisão e 0,4% por fome; `apendice_h_cont`
#: morre **0,6% por colisão e 99,4% por fome**. A cabeça resolveu colisão por completo — e
#: a máscara, que é o que a supervisiona, só conhece colisão. Sobrou uma árvore que é um
#: desviador de colisão perfeito e cega para inanição, e a política ótima disso é **andar
#: em círculo**. Aos 500 mil passos as duas execuções estão empatadas em ~1 ponto com ~96%
#: de fome; o `apendice_h` sai disso em 1 M (18,20 e 11% de fome) e o `apendice_h_cont`
#: fica em 100% de fome e nunca sai.
#:
#: É colapso de exploração, e o contrapeso está no paper. `temp_passos = 30` com episódios
#: de ~480 lances deixa **94% de cada episódio em τ = 0,25** desde a primeira iteração — o
#: agendamento de jogo de tabuleiro. O Apêndice D descreve outro para Atari: amostrar das
#: contagens de visita **o episódio inteiro**, com τ em degraus por fração do treino
#: (1,0 na primeira metade, 0,5 no terceiro quarto, 0,25 no último). `temp_esquema =
#: "treino"` é isso, é uma variável só a partir da execução que falhou, e não custa nada.
#:
#: Se ele também não sair do círculo, o problema é a recompensa esparsa e não a
#: temperatura — e aí o próximo é `apendice_h_f_cont`, para dar ao valor a resolução de
#: preferir comer mais cedo.
BRACO_PADRAO_MUZERO = "apendice_h_cont_temp"

#: `apendice_h_cont` foi escolhido por uma decomposição, e ela continua valendo — é o
#: braço que isolou a terminação. A margem real entre uma ação letal e uma segura é 14,38, e ela se reparte assim:
#:
#: =========================================  ========
#: o que o Q da árvore enxergaria              margem
#: =========================================  ========
#: hoje (sem terminação, cabeça escalar)       **0,03**
#: só recompensa perfeita, sem terminação      1,00
#: só terminação, com a cabeça de hoje         **13,37**
#: as duas                                     14,34
#: =========================================  ========
#:
#: **A terminação vale 93% do buraco e a cabeça categórica vale 7%** — e a terminação já
#: entrega os 13,37 *com a cabeça de recompensa ruim que existe hoje*. Então o primeiro
#: braço é o `apendice_h` mais `cabeca_cont`, e nada mais: **uma variável** a partir da
#: execução que já está gravada com 69,73. O Apêndice F (`apendice_h_f`) espera, e o
#: `apendice_h_f_cont` é a soma, para depois.
#: `apendice_h_f` existe por causa da autópsia do `apendice_h`.
#: Aquele braço **consertou a destilação** (49,26 → 69,73, oscilação zerada, `perda_pi` de
#: 3,09 para 0,56) e **não conseguiu ligar a busca**: com busca 68,09 contra 69,73 sem. A
#: causa medida não é o orçamento de busca nem o `c_puct` — é a cabeça escalar não
#: conseguir representar a morte. Ver o docstring de `snakeai/agents/muzero.py`.

_PRE_CFG_MUZERO = """BRACOS = {
    # ------------------------------------------------- a hipotese principal (§2.31)
    # `perda_pi` e uma SOMA CRUA sobre K+1 termos. O passo 0 - o unico que a metrica
    # oficial mede, porque `politica()` age sobre a observacao real - vale 14,5% dela
    # com unroll=5. O pseudocodigo do paper escala so os K passos imaginados por 1/K,
    # o que poe o passo 0 em ~46% qualquer que seja K. Medido em tools/diag_unroll.py.
    "normaliza_unroll":     {"normaliza_unroll": True},

    # o desenrolar longo SEM diluir o passo 0. E o `unroll10` feito do jeito certo.
    "unroll10_normalizado": {"unroll": 10, "normaliza_unroll": True},
    # o contraste: se o peso e o que importa, K curto com peso tambem anda - e custa
    # metade do tempo de parede por atualizacao
    "unroll2_normalizado":  {"unroll": 2, "normaliza_unroll": True},

    # ------------------------------------- a hipotese secundaria, CONTRA o paper
    # `perda_v` fica em ~0,19 em symlog, o que da uma banda de [6,7; 17,5] na escala
    # real - e e esse valor que o MCTS soma no backup. Mas 0,25 E O VALOR DO PAPER: o
    # Apendice H baixa o alvo de valor para 0,25 contra 1,0 de politica e recompensa,
    # exatamente para "avoid overfitting of the value function". Subir isto e ir CONTRA
    # o paper. O braco fica, porque a hipotese e testavel; a prioridade cai.
    "coef_valor_1":         {"coef_valor": 1.0},

    # ------------------------------------------ o regime de reuso do Reanalyse
    # 8 epocas x 256 / 1024 passos novos = 2,0 amostras por estado. O paper usa 0,1 no
    # MuZero puro e 2,0 no Reanalyse - e o Reanalyse REFAZ A BUSCA com a rede atual em
    # 80% das atualizacoes, mais rede alvo para o bootstrap.
    #
    # Duas saidas. `reuso_do_paper` volta ao reuso do MuZero puro, de graca, pagando em
    # orcamento de gradiente (§2.1). Os `reanalise_*` ficam com o reuso alto e trazem o
    # alvo fresco, pagando em busca. NAO rode nenhum antes de `normaliza_unroll` voltar:
    # se o conserto de graca resolver, isto aqui vira desnecessario.
    "reuso_do_paper":       {"epochs_por_iter": 1},

    # o alvo de politica do passo 0 refeito com a rede ATUAL, escrito de volta no
    # buffer. 0,8 e o numero do paper; 0,25 e o ponto em que o custo ainda cabe numa
    # noite. Custo medido em tools/diag_reanalise.py.
    "reanalise_25":         {"reanalise": 0.25},
    "reanalise_80":         {"reanalise": 0.80},
    # o Reanalyse com busca mais barata que a da coleta - desvio do paper, e o botao de
    # custo se 0,80 na busca cheia nao couber no tempo de parede
    "reanalise_80_sims12":  {"reanalise": 0.80, "reanalise_sims": 12},
    # a soma do que o Apendice G e o H mandam fazer e o repositorio nao fazia
    "normaliza_e_reanalise": {"normaliza_unroll": True, "reanalise": 0.80},

    # ------------------------------------------------------- a frescura do alvo
    # 50k transicoes sao ~49 iteracoes de atraso: o alvo de visitas veio de uma rede
    # `g` que ja nao existe. Nao ha Reanalyse aqui. As duas direcoes entram porque a
    # teoria nao decide: maior media mais versoes, menor traz alvos mais frescos.
    "memoria_200k":         {"memory_size": 200000},
    "memoria_20k":          {"memory_size": 20000},

    # -------------------------------------------- o que vai para o lado errado
    # PREVISAO PRE-REGISTRADA: fica igual ou pior que o controle. Sozinho, unroll=10
    # leva a fatia do passo 0 de 14,5% para 11,0%. Esta aqui para ser falsificavel.
    "unroll10":             {"unroll": 10},

    # PREVISAO PRE-REGISTRADA: nao ganha nada. O professor nao e o gargalo - o
    # `train_score` (que e o da busca) fica estavel em 58-60 de 2,5 M ate o fim,
    # enquanto a rede pura oscila entre 33 e 66. Melhorar o professor alarga o vao.
    "sims32":               {"num_simulations": 32, "sims_avaliacao": 32},

    # ------------------------------------------ Apendice F: cabeca categorica
    # O paper nao faz regressao escalar no valor nem na recompensa: projeta o alvo num
    # suporte discreto com two-hot e treina com entropia cruzada. Aqui a cabeca sempre
    # foi Dense(1) com erro quadratico. O suporte e dimensionado pelo dominio (teto 60
    # na escala real), e nao copiado do [-300,300] de Atari, que daria resolucao de ~3
    # pontos perto de zero num jogo cujo valor vive entre 0 e ~11. Ver §2.33.
    "categorico":           {"n_suporte": 121},
    # a transformacao do paper (R2D2) no lugar do symlog do DreamerV3 que esta la
    "transformacao_h":      {"transformacao": "h"},
    "categorico_h":         {"n_suporte": 121, "transformacao": "h"},

    # -------------------------------- Apendice D: o agendamento de Atari, nao o de
    # jogo de tabuleiro. Episodios aqui tem ~1200 lances, entao `temp_passos=30` poe
    # 97,5% do episodio em tau=0,25 desde a primeira iteracao. O paper, em Atari,
    # amostra o episodio INTEIRO com tau decaindo por passo de treino. Ver §2.34.
    "temp_de_treino":       {"temp_esquema": "treino"},

    # ---------------------------- Apendice G: replay priorizado, alpha=beta=1
    # P(i) ~ |v_i - z_i|^alpha: a distancia entre o valor que a BUSCA achou na raiz e o
    # retorno que o jogo entregou. Fixa na coleta - nao e o erro da rede, entao nao ha
    # atualizacao de prioridade como no PER do DQN. Hoje o sorteio e uniforme, que e o
    # que o paper faz nos jogos de tabuleiro; em Atari ele prioriza. Ver §2.35.
    "priorizado":           {"per": 1.0},

    # ================================================================================
    # AS DUAS COLUNAS PUBLICADAS, INTEIRAS
    # ================================================================================
    # O paper descreve DUAS configuracoes e elas nao se misturam:
    #
    #                              MuZero (Ap. G)      MuZero Reanalyse (Ap. H)
    #   amostras/estado            0,1                 2,0
    #   peso do alvo de valor      1,0                 0,25
    #   bootstrap                  n = 10              n = 5
    #   replay priorizado          alpha = beta = 1    idem
    #   busca refeita no alvo      nao                 80% das atualizacoes
    #   rede alvo para o valor     nao                 sim
    #
    # E o `07_muzero` de hoje pega UMA COLUNA DE CADA: `epochs_por_iter=8` com
    # `batch_size=256` da exatamente as 2,0 amostras por estado do Reanalyse e
    # `coef_valor=0,25` e o numero dele -- enquanto `n_step=10`, `per=0`, `reanalise=0` e
    # a ausencia de rede alvo sao a coluna do MuZero puro. O Apendice H e explicito em
    # que os numeros andam juntos: o reuso subiu de 0,1 para 2,0 E "several other
    # hyperparameters were adjusted -- primarily to increase sample reuse and avoid
    # overfitting of the value function".
    #
    # Reuso alto sem alvo fresco e a metade cara do Reanalyse sem a metade que a
    # justifica: cada amostra e treinada 20x mais que no MuZero puro, contra um alvo de
    # visitas produzido por uma rede `g` de dezenas de iteracoes atras. A leitura de
    # §2.31 -- "o professor esta bom e o aluno esta piorando de destila-lo" -- e o que
    # esse regime produz.
    #
    # `normaliza_unroll` entra nas DUAS: o "we scale the loss of each head by 1/K" esta
    # no Apendice G, que descreve o treino das duas variantes, e o H so lista os deltas.
    "apendice_h": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                   "reanalise": 0.80, "rede_alvo": 25},

    # A outra saida, e ela e barata: sair do regime de reuso em vez de sustenta-lo.
    # `epochs_por_iter=1` da 0,125 amostras por estado, o 0,1 do MuZero puro, e ai o alvo
    # velho deixa de ser problema porque cada amostra e vista uma vez. Custa orcamento de
    # gradiente (§2.1) -- e a previsao pre-registrada e que ele perde para o `apendice_h`,
    # porque 4.900 atualizacoes ja foram medidas como pouco neste ambiente.
    "apendice_g": {"normaliza_unroll": True, "per": 1.0, "coef_valor": 1.0,
                   "epochs_por_iter": 1},

    # ------------------------------------------- atribuicao: uma peca fora de cada vez
    # O `apendice_h` muda cinco coisas ao mesmo tempo, entao sozinho ele nao atribui
    # nada. Cada braco abaixo e o `apendice_h` MENOS uma peca, e a diferenca entre ele e
    # o `apendice_h` na MESMA SEMENTE e o que aquela peca vale. E a mesma estrutura do
    # `93_alphazero_ablacoes`.
    #
    # `rede_alvo=25` sao 200 passos de gradiente entre copias, ~0,5% do treino. O paper
    # NAO da o periodo para o MuZero Reanalyse -- e escolha nossa, e por isso ela tem
    # braco proprio.
    "h_sem_rede_alvo": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                        "reanalise": 0.80},
    "h_sem_reanalise": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                        "rede_alvo": 25},
    "h_sem_per":       {"normaliza_unroll": True, "n_step": 5,
                        "reanalise": 0.80, "rede_alvo": 25},
    "h_sem_n5":        {"normaliza_unroll": True, "per": 1.0,
                        "reanalise": 0.80, "rede_alvo": 25},
    "h_sem_normaliza": {"n_step": 5, "per": 1.0, "reanalise": 0.80, "rede_alvo": 25},

    # ================================================================================
    # APENDICE F POR CIMA DO H -- a cabeca que consegue representar "morri"
    # ================================================================================
    # A autopsia do `apendice_h` (`runs/muzero/unroll5_apendice_h/seed0`, com `g` salvo,
    # entao pela primeira vez a busca deu para ser aberta) achou isto:
    #
    #   o Q REAL de uma acao letal e -1,00 e o de uma acao segura e 13,38: uma margem
    #   de 14,38. O modelo ve 13,13 contra 13,24 -- margem 0,11. Compressao de 127x, e
    #   correlacao de 0,084 entre o Q imaginado e o real.
    #
    # E a culpa NAO e da dinamica. Medido: `g` separa as tres acoes no latente melhor que
    # a realidade (distancia 11,64 contra 7,58 do estado real, razao 1,53). A informacao
    # esta la; quem nao consegue le-la sao as cabecas.
    #
    # O modo de falha tem nome: a cabeca escalar treinada com erro quadratico REGRIDE
    # PARA A MEDIA de um alvo bimodal e raro. Acoes letais sao 5,7% das transicoes, entao
    # a media condicional e 0,057*(-1) + 0,943*13,4 = 12,6 -- e o modelo preve 13,13 para
    # a letal. Ele nao esta errando: esta acertando a media, que e o que o MSE pede.
    # Entropia cruzada sobre um suporte discreto NAO regride para a media: ela poe massa
    # em -1 e massa em +13 ao mesmo tempo. E o paper nunca fez regressao escalar.
    #
    # DIMENSIONAMENTO. O `categorico` que ja existia usa 121 atomos e symlog, o que da
    # espacamento 0,0685 no espaco transformado e **1,02 de resolucao real perto de
    # V = 13,4** -- mais grosso que o proprio sinal que ele precisa resolver. O paper usa
    # 601 atomos em [-300,300] com a transformacao `h`, ou seja espacamento 0,0555. Com
    # `teto_suporte = 60`, 249 atomos em `h` dao 0,05541: **o espacamento do paper**, e
    # 0,42 de resolucao real onde o valor deste jogo vive.
    #
    # E ha um terceiro motivo, que fecha a historia da quimera: `coef_valor = 0,25` e o
    # peso que o Apendice H da a uma cabeca de ENTROPIA CRUZADA. Aplica-lo a uma cabeca
    # de erro quadratico -- cuja perda vive em 0,05 em vez de ~5 -- e mais uma coluna
    # trocada. Com a cabeca categorica o 0,25 volta a significar o que significava.
    "apendice_h_f": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                     "reanalise": 0.80, "rede_alvo": 25,
                     "n_suporte": 249, "transformacao": "h"},

    # atribuicao dentro do Apendice F: e a cabeca categorica ou e a transformacao?
    # `symlog` cresce como log e `h` como raiz, entao `h` guarda mais resolucao longe de
    # zero -- que e onde este valor vive. Com 249 atomos o symlog da 0,485 de resolucao
    # real perto de 13,4 contra 0,420 do `h`: perto, e por isso o braco existe.
    "hf_symlog": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                  "reanalise": 0.80, "rede_alvo": 25, "n_suporte": 249},
    # e o dimensionamento importa? 121 atomos e o que o `categorico` sempre teve, e da
    # 0,875 de resolucao real com `h`. PREVISAO PRE-REGISTRADA: fica entre o `apendice_h`
    # e o `apendice_h_f`, mais perto do primeiro.
    "hf_121": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
               "reanalise": 0.80, "rede_alvo": 25,
               "n_suporte": 121, "transformacao": "h"},

    # ================================================================================
    # FORA DO PAPER: a cabeca de terminacao. Marca `+cont` na variante, sempre.
    # ================================================================================
    # O MuZero nao preve terminacao -- em Atari o modelo aprende que morrer rende a
    # recompensa terminal e segue rolando, e isso basta. Aqui nao, e a conta esta medida
    # em `runs/muzero/unroll5_apendice_h/seed0`:
    #
    #   Q real de uma acao letal   -1,00   |  Q real de uma segura   13,38  -> margem 14,38
    #   Q que o modelo imagina     13,13   |                         13,24  -> margem  0,11
    #
    # e 13,38 dos 14,38 vem de o EPISODIO ACABAR, nao da recompensa de -1. Mesmo com a
    # recompensa perfeita, um modelo sem terminacao enxerga margem 1,0. O Apendice F
    # (`apendice_h_f`) sobe de 0,11 para ~1,0; estes bracos vao atras dos 14x restantes.
    #
    # O `MCTS` nao muda uma linha: ele ja le `done` da dinamica, para a descida no no
    # terminal, nao o expande e zera o valor dele no backup. Faltava quem dissesse `done`.
    #
    # E A CABECA SOZINHA NAO CONSERTA NADA -- o par abaixo e a medicao disso, e ja foi
    # rodado em bancada (30 iteracoes, `resnet_tiny`):
    #
    #   ===========================  =================  ===================
    #                                 `cont_sem_mascara`  `cont` (com mascara)
    #   ===========================  =================  ===================
    #   P(fim | acao letal)           0,0073             **0,982**
    #   P(fim | acao segura)          0,0069             0,0066
    #   ordena letal acima de segura  34,5%              **100%**
    #   margem no Q da arvore         -0,11              **+1,53**
    #   ===========================  =================  ===================
    #
    # A causa e cobertura, nao capacidade. A coleta amostra da politica JA MASCARADA, entao
    # a fita tem 0,063% de transicoes letais -- e todas sao beco sem saida. A arvore, que
    # nao tem mascara abaixo da raiz, pergunta sobre um espaco com 11,57% de pares letais.
    # Entropia cruzada sobre 0,063% de positivos colapsa em "sempre continua".
    #
    # A supervisao que falta ja existe e e de graca: a PROPRIA MASCARA. O ambiente ja diz,
    # a cada passo, quais das tres acoes matam; o agente ja recebe esse vetor e ele ja esta
    # no buffer. Treinar a cabeca contra ele, para as tres acoes a partir da raiz, leva a
    # cobertura aos mesmos 11,57% que a arvore consulta. Custa ~60% mais chamadas de `g`
    # por passo de gradiente com `unroll = 5`.
    # ---------------------------------------------------- O BRACO A RODAR AGORA
    # `apendice_h` MAIS a terminacao, e nada mais: UMA variavel a partir da execucao que
    # ja esta gravada com 69,73. A decomposicao da margem diz por que e esta e nao a
    # cabeca categorica -- terminacao vale 13,37 dos 14,38, e ela entrega isso ate com a
    # cabeca de recompensa ruim que existe hoje. Ver `BRACO_PADRAO_MUZERO`.
    "apendice_h_cont":   {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                          "reanalise": 0.80, "rede_alvo": 25, "cabeca_cont": True},

    # ---------------------------------------------------- O BRACO A RODAR AGORA
    # `apendice_h_cont` MAIS o agendamento de temperatura de Atari (Apendice D). Uma
    # variavel a partir da execucao que colapsou. A cabeca de terminacao funcionou -- a
    # correlacao do Q da arvore com o real subiu de 0,084 para 0,964 e a busca virou
    # positiva -- mas ela resolveu colisao por completo e a arvore virou um circulador:
    # 0,6% de mortes por colisao contra 99,4% por fome, o espelho exato do `apendice_h`.
    #
    # `temp_passos=30` com episodios de ~480 lances deixa 94% do episodio em tau=0,25
    # desde a primeira iteracao. O Apendice D manda outra coisa em Atari: amostrar o
    # episodio INTEIRO, com tau em degraus por fracao do treino. E o contrapeso que falta,
    # e ele nao custa nada.
    "apendice_h_cont_temp": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                             "reanalise": 0.80, "rede_alvo": 25, "cabeca_cont": True,
                             "temp_esquema": "treino"},

    "cont":              {"cabeca_cont": True},
    # o controle que atribui: a cabeca existe, a cobertura nao. PREVISAO PRE-REGISTRADA:
    # inerte, indistinguivel do `controle`.
    "cont_sem_mascara":  {"cabeca_cont": True, "cont_da_mascara": False},

    # e a soma: a coluna do Apendice H, a cabeca categorica do F, e a terminacao.
    # E O BRACO QUE PODE FAZER A BUSCA VALER ALGUMA COISA neste dominio -- e o unico
    # que nao e o MuZero do paper, o que fica dito no nome.
    "apendice_h_f_cont": {"normaliza_unroll": True, "n_step": 5, "per": 1.0,
                          "reanalise": 0.80, "rede_alvo": 25,
                          "n_suporte": 249, "transformacao": "h",
                          "cabeca_cont": True},

    # ---------------------------------------------------------- controle e soma
    # reproduz `muzero/unroll5/seed0` (final 49,26 / melhor 66,05) sob o codigo e a
    # assinatura atuais. So vale rodar se a assinatura do pacote tiver mudado.
    "controle": {},
    # tudo o que o paper manda e o repositorio nao fazia, mais o desenrolar longo.
    # `coef_valor` saiu daqui: 0,25 E o numero do Apendice H.
    "tudo": {"normaliza_unroll": True, "reanalise": 0.80, "unroll": 10,
             "memory_size": 200000},
}
print(f"braco: {BRACO}  (o padrao e o 07_muzero; aqui se ACRESCENTA uma coisa a ele)")
for _k, _v in sorted(BRACOS[BRACO].items()) or [("(nada)", "controle")]:
    print(f"   {_k} = {_v!r}")

"""

# ---------------------------------------------------------------------------------
# LBC -- o ensaio. Diferente do ensaio do AlphaZero, este roda na configuracao REAL e
# nao numa reduzida: o que ele precisa medir -- o orcamento de gradiente -- so aparece
# quando as cabecas comecam a divergir de verdade, e isso depende da rede e do lote.
# Ver `docs/LBC.md` 2.13.
ENSAIO_LBC_MD = """## Ensaio — 3 minutos antes de queimar uma hora

Esta célula roda **30 iterações da configuração real** (≈ 500 mil passos, 10% do
orçamento) e imprime os números que decidem se vale continuar. Não é uma versão reduzida:
o que ela precisa medir — a fome de gradiente — só aparece quando as cabeças começam a
divergir, e isso depende da rede e do lote de verdade.

Nada é gravado em `runs/` nem nos checkpoints; o agente do ensaio é descartado depois.

| sinal | saudável | o que significa se sair errado |
|---|---|---|
| `upd` (atualizações por iteração) | **acima de 70% do teto** | é o número que matou as três execuções anteriores. O teto é `epochs × minibatches`, então ele muda com o braço: 128 na maioria, **32** no `bala_lote_grande` |
| amostras-gradiente (no rodapé) | **acima de ~15 M** | é a moeda que importa, não a contagem de atualizações: o `96_ppo_orcamento_esparso` processa 14,7 M em só 2.400 atualizações de lote 6.144 e marca 64,56, enquanto o `10_lbc` processava 1,8 M em 3.524 de lote 512 e marcava 38,82 |
| `pol` (políticas ativas) | igual a `n_politicas` | abaixo disso alguma cabeça gasta a região de confiança muito mais rápido que as outras |
| `kl` / `klmax` | próximos, `klmax` < 0,045 | muito separados = uma cabeça agitada arrastando as outras |
| `pior` (`competencia_pior_membro`) | acima de ~0,4 | **perto de zero é uma membro morta** — foi ela que estragou o `H_shaping` (π2 valia 2,03 com 99% de fome). Sai `nan` nas primeiras iterações, até o bandit juntar `mab_min_puxadas` episódios por braço |
| `mist` (`ganho_da_mistura`) | acima de 1 | abaixo de 1 o mapeamento híbrido está custando em vez de render |
| `div` (divergência) | sobe devagar, sem explodir | acima de ~10 as cabeças estão irreconciliáveis e o tronco compartilhado está sendo rasgado |
| `H(mu)` | acima de 0,15 | perto de zero o espaço de comportamento degenerou num ponto |
| `nov` (`novidade_media`) | entre ~0,6 e ~0,9, **caindo** | só existe com `betas`. Colada em 1,0 é bônus de sobrevivência disfarçado — o piso medido no ambiente é ~0,68, e o que entra na recompensa é a versão *centrada* (`nan` = eixo desligado) |
| `disc` (`mab_discordancia`) | qualquer valor, **lido junto de `pior`/`mist`** | só existe com `n_bandits > 1`. Zero quer dizer que os membros querem o mesmo braço — o que é **certo** quando um braço é claramente melhor, e é sintoma só quando os braços estão empatados (é aí que um bandit único trava sobre ruído). `nan` = bandit único |

**O que este ensaio não certifica.** Ele mede meia hora de treino em três minutos, então
pega configuração errada, membro nascendo morta e freio disparando cedo. Ele **não** prevê
o score final: 30 iterações não bastam para nenhuma política ficar boa, e `pior`/`mist`
ainda são ruído nas primeiras iterações. Um ensaio limpo autoriza gastar a hora; não
promete o resultado.
"""

ENSAIO_LBC_CODE = '''import numpy as np

_cfg_ensaio = {**asdict(cfg)}
for _k in ("ckpt_dir", "runs_dir"):
    _cfg_ensaio.pop(_k, None)
# `total_steps` fica o REAL: os agendamentos (lr, shaping por politica, coeficiente de
# entropia) sao funcao da fracao do orcamento, e encurta-lo mediria outra configuracao.
_cfg_ensaio.update(eval_every_steps=10**9, log_every_steps=10**9,
                   salvar_gif=False, salvar_grafico=False,
                   ckpt_dir="/tmp/ensaio_lbc", runs_dir="/tmp/ensaio_lbc")
_ens = LBC(LBCConfig(**_cfg_ensaio))

print(f"populacao: {_ens.cfg.n_politicas} politicas | avaliada = pi{_ens.indice_alvo}"
      f" (gamma={_ens.cfg.gamma})")
_sh = _ens.shaping_por_politica()
print(f"shaping por politica no passo 0: "
      f"{'desligado (H = gamma so)' if _sh is None else np.round(_sh, 3)}")
_, _w = _ens.espaco.amostrar(np.full(2048, _ens.indice_alvo, dtype=np.int64))
print(f"o braco 'omega ~ pi{_ens.indice_alvo}' entrega peso "
      f"{_w[:, _ens.indice_alvo].mean():.3f} nessa politica "
      f"(concentracao={_ens.cfg.concentracao_omega:g})")
print(f"bracos no espaco de comportamento: {_ens.mab.n}")
print()

print(f"{'iter':>5} {'score':>6} {'upd':>5} {'pol':>4} {'kl':>7} {'ent':>6} "
      f"{'H(mu)':>6} {'div':>6} {'acordo':>7} {'pior':>6} {'mist':>6} {'nov':>6} {'disc':>6}")
_hist = []
for _i in range(1, 31):
    _st = _ens.iterate(); _ens.iteration = _i; _hist.append(_st)
    if _i % 5:
        continue
    _g = lambda k: _st.get(k, float("nan"))
    print(f"{_i:>5} {(_st.get('train_score_mean') or 0):>6.2f} "
          f"{_st['atualizacoes']:>5} {_g('politicas_ativas'):>4.0f} "
          f"{_g('kl'):>7.4f} {_g('ent'):>6.3f} "
          f"{_g('entropia_comportamento'):>6.3f} {_g('divergencia_populacao'):>6.2f} "
          f"{_g('acordo_argmax'):>7.3f} {_g('competencia_pior_membro'):>6.2f} "
          f"{_g('ganho_da_mistura'):>6.2f} {_g('novidade_media'):>6.3f} "
          f"{_g('mab_discordancia'):>6.3f}")

_upd = float(np.mean([h["atualizacoes"] for h in _hist[5:]]))
_teto = cfg.epochs * cfg.minibatches
# `nan` enquanto o bandit nao junta `mab_min_puxadas` episodios por braco -- normal nas
# primeiras iteracoes, e por isso a media so olha o que ja e finito
_media = lambda vs: float(np.mean(vs)) if len(vs) else float("nan")
_pior = _media([v for v in (h.get("competencia_pior_membro", np.nan) for h in _hist[10:])
                if np.isfinite(v)])
_mist = _media([v for v in (h.get("ganho_da_mistura", np.nan) for h in _hist[10:])
                if np.isfinite(v)])
_div = float(_hist[-1].get("divergencia_populacao", float("nan")))
_hmu = float(np.mean([h["entropia_comportamento"] for h in _hist[5:]]))

print()
_lote = cfg.num_envs * cfg.rollout
_mb = max(1, _lote // cfg.minibatches)
_iters = cfg.total_steps / _lote
_amostras = _upd * _mb * _iters
print(f"orcamento de gradiente: {_upd:.0f} de {_teto} atualizacoes por iteracao "
      f"({100*_upd/_teto:.0f}%), minilote {_mb:,}")
print(f"  -> {_upd*_iters:,.0f} atualizacoes e {_amostras/1e6:.1f} M amostras-gradiente "
      f"na execucao inteira")
print(f"  -> o PPO faz 38.374 atualizacoes de 512 = 19,6 M amostras-gradiente")
# a moeda que importa e amostras-gradiente, nao atualizacoes: o
# `96_ppo_orcamento_esparso` faz 2.400 atualizacoes de lote 6.144 (14,7 M) e marca 64,56,
# enquanto o `10_lbc` fazia 3.524 de lote 512 (1,8 M) e marcava 38,82
if _amostras < 12e6:
    print(f"  -> {_amostras/19.6e6:.0%} do PPO. Mesmo o braco esparso do PPO processa "
          "14,7 M e marca 64,56.")

_avisos = []
if _upd < 0.35 * _teto:
    _avisos.append(f"PARE: {_upd:.0f}/{_teto} atualizacoes por iteracao. E o mesmo regime "
                   "que deixou as tres execucoes anteriores subtreinadas. Rode "
                   "`bala_kl_medio` para ver se a contabilidade do KL e a culpada, ou "
                   "baixe `lr_start`.")
elif _upd < 0.7 * _teto:
    _avisos.append(f"atencao: {_upd:.0f}/{_teto} atualizacoes por iteracao. Vai treinar, "
                   "mas com menos gradiente que o PPO -- leia a curva com isso em mente.")
if np.isfinite(_pior) and _pior < 0.25:
    _avisos.append(f"PARE: competencia_pior_membro = {_pior:.2f}. Uma politica da "
                   "populacao esta nascendo morta, como a pi2 do H_shaping (2,03 pontos, "
                   "99% de fome). Ela vai assinar 1/P de cada acao a execucao inteira.")
if np.isfinite(_mist) and _mist < 0.75:
    _avisos.append(f"atencao: ganho_da_mistura = {_mist:.2f}. Misturar esta custando em "
                   "vez de render -- e o resultado que o braco `pop1` existe para medir.")
if np.isfinite(_div) and _div > 10:
    _avisos.append(f"atencao: divergencia_populacao = {_div:.1f} nats ja no ensaio. As "
                   "cabecas estao irreconciliaveis e o tronco compartilhado paga por isso.")
if _hmu < 0.15:
    _avisos.append(f"PARE: entropia do comportamento = {_hmu:.3f}. O espaco de "
                   "comportamento degenerou num ponto (docs/LBC.md 2.6).")
_nov = _media([v for v in (h.get("novidade_media", np.nan) for h in _hist[10:])
               if np.isfinite(v)])
if np.isfinite(_nov) and _nov > 0.95:
    _avisos.append(f"atencao: novidade = {_nov:.3f}, quase constante. Sem centragem isso "
                   "seria bonus de sobrevivencia; confira `betas_centrados`.")
_disc = _media([v for v in (h.get("mab_discordancia", np.nan) for h in _hist[10:])
                if np.isfinite(v)])
# discordancia zero SO e sintoma quando os bracos estao empatados; com um braco
# claramente melhor, concordar e o comportamento correto
if (np.isfinite(_disc) and _disc < 0.02
        and np.isfinite(_pior) and _pior > 0.8):
    _avisos.append(f"atencao: discordancia entre os bandits = {_disc:.3f} com os bracos "
                   f"empatados (pior={_pior:.2f}). O conjunto esta agindo como um bandit "
                   "so justamente onde ele deveria se espalhar.")

print()
if _avisos:
    for _a in _avisos:
        print(f"  * {_a}")
else:
    print("  nada acusou. Pode gastar a hora.")

del _ens
'''


#: `param_braco` do spec aponta para uma destas entradas. Cada uma e a lista do
#: `@param`, o braco pre-selecionado e o dicionario que a celula de parametros carrega.
#: A conferencia em `monta_notebook` garante que a lista e o dicionario nao divirjam.
VARREDURA_MD = """## Varredura de `kl_max` — a medição principal

**Esta célula é a que responde à pergunta.** A dos braços, logo abaixo, é secundária.

A pergunta certa não é *"qual braço reduz a razão"* — isso é uma comparação de sete vias, de
uma estatística com cauda pesada, com mediadores que agem em silêncio. É:

> **A KL entregue responde à KL pedida?**

Isso se mede com **um agente só**, o padrão, variando `kl_max` por duas décadas. A resposta
é a inclinação da reta em log–log:

| inclinação | o que significa |
|---|---|
| **≈ 1** | a região de confiança funciona: pedir metade entrega metade |
| **≈ 0** | existe um **piso**, e `kl_max` é decorativo acima dele |
| entre 0 e 1 | responde em parte, com ganho sistemático |

Por que isto é robusto e a comparação de braços não era: é a resposta de um sistema ao
próprio input de controle, no mesmo agente, com todo o resto constante. Não depende de
comparar configurações diferentes, nem de acreditar em nenhuma hipótese sobre a causa.

**Duas colunas existem para a medição se autodenunciar.** `no teto` é a fração de
atualizações em que `η` bateu em `lr_start` — alto significa que o passo deixou de ser
governado por `kl_max` e a linha não vale. `clipado` é a fração de variáveis em que o
`clipnorm` mordeu — ele age **por variável, sobre a direção já pré-condicionada**, e medindo
aqui pela primeira vez ele aparece em ~33% das variáveis no padrão. Foram esses dois
mediadores que fizeram duas conclusões anteriores medirem outra coisa sem avisar.

**O aquecimento importa e agora é explícito.** O `baselines` usa `cold_iter = 100` antes de
confiar nos fatores do K-FAC; este repositório não tem cold start. Medindo com 60
atualizações o controle deu 7,4×; com 300, **1,2×**. `AQUECIMENTO` descarta as primeiras, e
a tabela por terços mostra o que sobra da decida.
"""

VARREDURA_CODE = '''import gc
import time

import numpy as np

KL_ALVOS = "2e-3, 5e-3, 1.5e-2, 5e-2, 1.5e-1"  # @param {type:"string"}
ITERS = 300         # @param {type:"integer"}
AQUECIMENTO = 100   # @param {type:"integer"}
ENVS = 512          # @param {type:"integer"}
SEMENTES = "0"      # @param {type:"string"}

_alvos = [float(x) for x in KL_ALVOS.split(",") if x.strip()]
_sems = [int(x) for x in SEMENTES.split(",") if x.strip()]

print(f"{ITERS} atualizacoes por alvo ({AQUECIMENTO} de aquecimento descartadas) · "
      f"{ENVS} ambientes · {REDE} · kl_calibrado=False")
print()
print(f"{'kl_max':>9} {'sem':>4} {'KL entregue':>12} {'IQR':>16} {'razao':>7} "
      f"{'no teto':>8} {'clipado':>8} {'s':>5}")

_pontos, _tercos = [], {}
for _sem in _sems:
    for _alvo in _alvos:
        _t0 = time.time()
        _c = ACKTRConfig(seed=_sem, net=REDE, num_envs=ENVS, kl_max=_alvo,
                         kl_calibrado=False, total_steps=10**9,
                         eval_every_steps=10**9, log_every_steps=10**9,
                         salvar_gif=False, salvar_grafico=False,
                         ckpt_dir="/tmp/diag_kl", runs_dir="/tmp/diag_kl")
        _ag = ACKTR(_c)
        _kl, _no_teto, _clip = [], [], []
        for _i in range(ITERS):
            _st = _ag.iterate()
            if not _st or _st.get("kl") is None:
                continue
            _kl.append(_st["kl"])
            _no_teto.append(1.0 if _st["lr"] >= _st["lr_teto"] * 0.999 else 0.0)
            _clip.append(_st.get("frac_clipado", 0.0))
        _v = np.array(_kl[AQUECIMENTO:] or _kl)
        _q1, _med, _q3 = np.quantile(_v, [0.25, 0.5, 0.75])
        _nt = float(np.mean(_no_teto[AQUECIMENTO:] or _no_teto))
        _cl = float(np.mean(_clip[AQUECIMENTO:] or _clip))
        _pontos.append({"kl_max": _alvo, "semente": _sem, "kl": float(_med),
                        "q1": float(_q1), "q3": float(_q3), "razao": float(_med / _alvo),
                        "no_teto": _nt, "clipado": _cl, "n": int(_v.size)})
        print(f"{_alvo:>9.4f} {_sem:>4} {_med:>12.5f} "
              f"[{_q1:>6.4f};{_q3:>7.4f}] {_med / _alvo:>6.1f}x "
              f"{_nt:>7.0%} {_cl:>7.0%} {time.time() - _t0:>4.0f}s", flush=True)
        # a queda do aquecimento, em tercos, para ela nao se esconder na mediana
        _n3 = max(len(_kl) // 3, 1)
        _tercos[(_sem, _alvo)] = [float(np.median(_kl[i * _n3:(i + 1) * _n3]))
                                  for i in range(3)]
        del _ag
        gc.collect()

# --- a estatistica que decide: inclinacao em log-log
print()
# A inclinacao SO pode ser lida sobre as linhas em que eta nao saturou. Incluir uma
# linha com `no teto` alto mistura a resposta ao alvo com a resposta ao TETO, e produz
# uma inclinacao intermediaria que nao existe. Aconteceu: com as cinco linhas deu 0,44,
# com as tres validas deu 0,08.
def _inclinacao(_ps):
    if len({p["kl_max"] for p in _ps}) < 2:
        return float("nan")
    return float(np.polyfit(np.log10([p["kl_max"] for p in _ps]),
                            np.log10([max(p["kl"], 1e-12) for p in _ps]), 1)[0])

_validos = [p for p in _pontos if p["no_teto"] < 0.10]
_incl_todos = _inclinacao(_pontos)
_incl = _inclinacao(_validos)
print(f"inclinacao log-log da KL entregue contra a pedida: {_incl:.2f}   "
      f"({len(_validos)} de {len(_pontos)} linhas)")
if len(_validos) < len(_pontos):
    print(f"  (com TODAS as linhas daria {_incl_todos:.2f}, e seria leitura errada: as")
    print(f"   linhas com `no teto` alto respondem ao TETO, nao ao alvo)")
if _incl > 0.8:
    print("  ~1 -> a regiao de confianca RESPONDE: pedir metade entrega metade.")
elif _incl < 0.25:
    print("  ~0 -> existe um PISO. `kl_max` e decorativo acima dele, e a 'razao' de")
    print("        qualquer braco mede a distancia ate esse piso, nao curvatura.")
else:
    print("  entre 0 e 1 -> responde em parte, com ganho sistematico.")
if len(_validos) < len(_pontos):
    _fora = [f"{p['kl_max']:g}" for p in _pontos if p["no_teto"] >= 0.10]
    print(f"  FORA DA LEITURA por `no teto` alto: kl_max = {', '.join(_fora)}. Ali o")
    print("  passo e governado por `lr_start`, nao por `kl_max`. Para medi-las, suba")
    print("  `lr_start` e repita — ou ignore-as, se o alvo real do treino for menor.")
if len(_validos) < 3:
    print("  POUCAS LINHAS VALIDAS: a inclinacao acima vale pouco. Acrescente alvos")
    print("  menores, que e onde eta nao satura.")
# a dispersao decide se as medianas sao distinguiveis entre si
_disp = np.median([(p["q3"] - p["q1"]) / max(p["kl"], 1e-12) for p in _validos]) \
    if _validos else float("nan")
_faixa = (max(p["kl"] for p in _validos) / min(p["kl"] for p in _validos)) \
    if _validos else float("nan")
print()
print(f"IQR/mediana tipico: {_disp:.1f}  ·  as entregues variam {_faixa:.2f}x enquanto os")
print(f"alvos variam {max(p['kl_max'] for p in _validos) / min(p['kl_max'] for p in _validos):.1f}x"
      if _validos else "")
if _validos and _faixa < 2.0 and _disp > 1.0:
    print("  A variacao entre as linhas e MENOR que a dispersao dentro de cada uma:")
    print("  as medianas nao sao distinguiveis, o que reforca o veredito de piso.")

print()
print("aquecimento (mediana da KL por terco da execucao):")
print(f"{'kl_max':>9} {'sem':>4} {'1o':>10} {'2o':>10} {'3o':>10}")
for (_sem, _alvo), _t in _tercos.items():
    print(f"{_alvo:>9.4f} {_sem:>4} {_t[0]:>10.5f} {_t[1]:>10.5f} {_t[2]:>10.5f}")

_DIAG = os.path.join(PASTA, "varredura_kl.json")
with open(_DIAG, "w", encoding="utf-8") as _f:
    json.dump({"rede": REDE, "envs": ENVS, "iters": ITERS,
               "aquecimento": AQUECIMENTO, "inclinacao_log_log": _incl,
               "inclinacao_todas_as_linhas": _incl_todos,
               "linhas_validas": [p["kl_max"] for p in _validos],
               "assinatura_pacote": ASSINATURA_PACOTE, "plataforma": detecta(),
               "pontos": _pontos,
               "tercos": {f"s{_s}_kl{_a}": _t for (_s, _a), _t in _tercos.items()}},
              _f, indent=1, ensure_ascii=False)
print()
print("gravado em", _DIAG)
entregar_arquivo(_DIAG)
'''


DIAG_KL_MD = """## Diagnóstico da KL — 15 minutos antes de gastar 3 horas

**Rode esta célula antes de escolher um braço.** A pergunta deste notebook é sobre a KL
**por atualização**, não sobre o score no fim — e ela se responde em ~3 min por braço numa
T4, contra 0,5 h de treino completo por braço. O treino serve para *confirmar* o que aqui
aparecer, e para ligar a KL ao score.

`escala_kl` devolve `η = √(2·kl_max / Δᵀ∇)`: o passo tal que **uma** atualização `ηΔ`
induz `kl_max`. A razão `KL_medida / KL_pedida` deveria ser ~1. A execução de 5 M mediu
**4,4× a 12,4×**, e a revisão atribuiu isso à Fisher aproximada — que é a premissa do
ACEKTR. Esta célula testa as duas explicações concorrentes que não são a Fisher.

`kl_calibrado = False` em todos os braços, e isso **não é detalhe**: ligado, ele mede a
razão e pede `kl_max/c`, de modo que a KL entregue converge para o alvo *qualquer que seja
a causa*. Medir com ele ligado responderia sempre "está calibrado".

| se a razão cair para ~1 em… | a causa é… |
|---|---|
| `sem_momento` | o momento — mas o braço joga fora a redução de variância junto |
| `momento_descontado` | o momento, com o conserto do `baselines` (`lr = η·(1−μ)`) |
| `sem_clip` | o `clipnorm` do PPO caindo sobre a direção já pré-condicionada |
| **nenhum** | a Fisher aproximada — a §2 sobrevive e o ACEKTR mantém a premissa |

**A forma importa.** Medido em CPU: na forma do contrato (512×5, `resnet_small`) o
`controle` dá 15,3×; numa forma reduzida (64×5, `resnet_tiny`) dá **0,9×** — o fenômeno
some. Lote 8× menor, estouro 17× menor, que é o que a hipótese do momento prevê e a da
Fisher não. Não encolha `ENVS` para economizar: você mediria outra coisa.

**E a forma mudou.** Tudo que está escrito acima e em `docs/diag_acktr_kl.json` — os 7,4×
do controle, o piso da KL em ~0,0186, os 15,3× do `sem_clip` — foi medido com
`rollout = 5`, que era o que o `ACKTRConfig` herdava do `A2CConfig` entre 21/08 e 01/09.
O `rollout` voltou a ser **16** (declarado, não herdado: ver a nota em `ACKTRConfig`), e
com ele o lote por atualização é 3,2× maior. Pela própria regra do parágrafo anterior,
lote maior desloca o fenômeno — então esta célula **remede**, não confirma. Se os números
vierem diferentes, o resultado novo é o que vale.

**Bracos de treino.** Os quatro últimos (`rollout5`, `calibrado_v1`, `calibrado_debias`,
`calibrado_debias_prior1`) não aparecem aqui: eles mexem na calibração, que esta célula
desliga em todos por construção. Eles se respondem treinando, e a célula de treino abaixo
é o lugar deles.
"""

DIAG_KL_CODE = '''import gc
import time

import numpy as np

ITERS = 60      # @param {type:"integer"}
ENVS = 512      # @param {type:"integer"}
SO_ESTES = ""   # @param {type:"string"}

# `kl_calibrado=False` entra aqui e nao vem do BRACOS: a calibracao esconde a causa.
# E por isso mesmo os bracos de treino ficam de fora: o que eles mexem E a calibracao,
# entao aqui eles virariam copias do `controle` - duplicados silenciosos na tabela.
_ARMS = {k: {**v, "kl_calibrado": False}
         for k, v in BRACOS.items() if k not in BRACOS_SO_TREINO}
if BRACOS_SO_TREINO:
    print(f"fora desta celula (so treino): {', '.join(BRACOS_SO_TREINO)}")
if SO_ESTES.strip():
    _ARMS = {k: _ARMS[k] for k in
             [x.strip() for x in SO_ESTES.split(",") if x.strip()]}
# `controle` primeiro, sempre: as fracoes do resumo sao contra ele, e uma sessao que caia
# no meio (Colab desconecta, a cota do Kaggle acaba) deixaria a tabela ilegivel sem ele.
if "controle" in _ARMS:
    _ARMS = {"controle": _ARMS.pop("controle"), **_ARMS}

print(f"{ITERS} atualizacoes por braco · {ENVS} ambientes · rollout={ACKTRConfig.rollout}"
      f" · {REDE} · kl_calibrado=False em todos")
if ACKTRConfig.rollout != 5:
    print("ATENCAO: os numeros gravados em `docs/diag_acktr_kl.json` (7,4x no controle, o")
    print("PISO da KL em ~0,0186) foram medidos com rollout=5, que era o default herdado")
    print("do A2C ate 01/09. Com o rollout restaurado o lote por atualizacao e 3,2x maior")
    print("e nada garante que eles se reproduzam - esta celula os REMEDE, nao os confirma.")
print()
print(f"{'braco':>24} {'KL mediana':>11} {'razao':>8} {'p90':>8} "
      f"{'no teto':>7} {'eta med':>9} {'s':>6}")
_linhas, _diag2 = {}, {}
for _nome, _extra in _ARMS.items():
    _t0 = time.time()
    _c = ACKTRConfig(seed=SEMENTE, net=REDE, num_envs=ENVS, total_steps=10**9,
                     eval_every_steps=10**9, log_every_steps=10**9,
                     salvar_gif=False, salvar_grafico=False,
                     ckpt_dir="/tmp/diag_kl", runs_dir="/tmp/diag_kl", **_extra)
    _ag = ACKTR(_c)
    _r, _eta, _teto = [], [], []
    for _i in range(ITERS):
        _st = _ag.iterate()
        if _st and _st.get("kl") is not None:
            _r.append(_st["kl"] / max(_st.get("kl_alvo_efetivo") or _c.kl_max, 1e-12))
            # `escala_kl` devolve `min(lr_max, sqrt(2*kl_max/quad))`. Quando o minimo
            # escolhe `lr_max`, a regiao de confianca esta SATURADA: o passo deixou de
            # ser governado por `kl_max` e a KL entregue nao responde mais ao alvo.
            # Quando eta e minusculo sem estar no teto, `quad` estourou - que e o unico
            # jeito de a KL sair exatamente zero.
            _eta.append(_st["lr"])
            _teto.append(_st["lr_teto"])
    # as 20 primeiras rodam com a media movel do K-FAC ainda crua (o `baselines` tem um
    # `cold_iter=100` que este repositorio nao tem) e ficam de fora da mediana
    _v = np.array(_r[20:] or _r)
    _e, _t = np.array(_eta[20:] or _eta), np.array(_teto[20:] or _teto)
    _linhas[_nome] = float(np.median(_v))
    _diag2[_nome] = {"frac_no_teto": float(np.mean(_e >= _t * 0.999)),
                     "eta_mediano": float(np.median(_e)),
                     "eta_min": float(_e.min()), "teto": float(np.median(_t))}
    print(f"{_nome:>24} {float(np.median(_v)) * _c.kl_max:>11.5f} "
          f"{_linhas[_nome]:>7.1f}x {np.quantile(_v, 0.9):>7.1f}x "
          f"{_diag2[_nome]['frac_no_teto']:>7.0%} {_diag2[_nome]['eta_mediano']:>9.2e} "
          f"{time.time() - _t0:>5.0f}s", flush=True)
    del _ag
    gc.collect()        # sete agentes em sequencia; o traco de cada um segura memoria

_base = _linhas.get("controle")
print()
if _base is None:
    print("sem o braco `controle`, nao ha contra o que comparar.")
elif _base < 1.5:
    # sem estouro no controle nao ha excesso a atribuir, e a divisao por (base-1)
    # imprimiria um numero absurdo. Quase sempre significa forma reduzida demais.
    print(f"SEM ESTOURO: o controle deu {_base:.1f}x — a regiao de confianca esta")
    print("entregando o que pede, e nao ha excesso a atribuir a braco nenhum.")
    print("Isso e um RESULTADO, nao uma falha da medicao. Com 60 atualizacoes o mesmo")
    print("controle deu 7,4x e com 300 deu 1,2x: o estouro era aquecimento do K-FAC.")
    print("Compare `KL mediana` entre `controle` e `kl_do_paper`: se as duas forem")
    print("parecidas apesar de os alvos diferirem 7,5x, o que existe e um PISO.")
else:
    print("fracao do EXCESSO removida (1,0x e o alvo; o excesso e `razao - 1`):")
    for _n, _q in _linhas.items():
        if _n == "controle":
            continue
        _f = 1.0 - max(_q - 1, 0) / (_base - 1)
        _lado = "ABAIXO do alvo" if _q < 0.8 else "acima" if _q > 1.25 else "no alvo"
        print(f"  {_n:>24}: {_f:6.1%}   (razao {_q:.1f}x, {_lado})")
    print()
    print("`no teto` e a fracao de atualizacoes em que eta bateu em `lr_start`. Alto")
    print("significa REGIAO DE CONFIANCA SATURADA: o passo deixou de ser governado por")
    print("`kl_max`, e a razao medida nao mede erro de Fisher nenhum - mede o teto.")
    print("`eta med` minusculo COM `no teto` em 0% e o caso oposto: `quad` estourou e o")
    print("passo virou nada, que e como a KL sai exatamente zero.")

# O numero precisa sobreviver ao fim da sessao. Este diagnostico nao cria um `registro`
# (nao ha treino nenhum aqui), entao ele nao entra no .zip da execucao la embaixo — e sem
# isto o resultado seria print no console, que some quando o Colab desconecta.
_DIAG = os.path.join(PASTA, "diag_acktr_kl.json")
with open(_DIAG, "w", encoding="utf-8") as _f:
    json.dump({"iters": ITERS, "envs": ENVS, "rede": REDE, "semente": SEMENTE,
               "rollout": ACKTRConfig.rollout,
               "assinatura_pacote": ASSINATURA_PACOTE,
               "plataforma": detecta(), "razoes": _linhas, "passo": _diag2,
               "bracos": {k: v for k, v in _ARMS.items()}}, _f,
              indent=1, ensure_ascii=False)
print()
print("gravado em", _DIAG)
entregar_arquivo(_DIAG)
'''


BRACOS_ACKTR = [
    # --- diagnostico da KL (calibracao desligada; rodam na celula curta) -------------
    # os dois suspeitos que nao sao a Fisher, e as combinacoes
    "sem_momento", "momento_descontado", "sem_clip", "sem_momento_sem_clip",
    # o alvo do paper, que o repositorio nao usa
    "kl_do_paper", "kl_do_paper_descontado",
    # controle
    "controle",
    # --- treino (calibracao LIGADA; a celula curta pula estes) ----------------------
    # a regressao do rollout, testada de frente
    "rollout5",
    # de onde vem o ganho da calibracao acordar mais cedo
    "calibrado_v1", "calibrado_debias", "calibrado_debias_prior1",
    # tudo o que se sustenta, junto, para UMA execucao
    "definitiva",
]

#: Bracos que so fazem sentido TREINANDO, porque o que eles mexem e a calibracao — e a
#: celula de diagnostico desliga a calibracao em todos, por construcao. Rodar
#: `calibrado_debias` la produziria uma linha identica ao `controle` e um duplicado
#: silencioso na tabela, que e a classe de erro que este notebook existe para evitar.
BRACOS_SO_TREINO_ACKTR = ("rollout5", "calibrado_v1", "calibrado_debias",
                          "calibrado_debias_prior1", "definitiva")

BRACO_PADRAO_ACKTR = "definitiva"

_PRE_CFG_ACKTR = """BRACOS = {
    # `kl_calibrado=False` em TODOS: ligado, ele mede a razao e pede `kl_max/c`, de modo
    # que a KL entregue converge para o alvo QUALQUER que seja a causa. Medir com ele
    # ligado responderia sempre "esta calibrado". Ver §2.36.

    # ------------------------------------------------- o suspeito numero um: o momento
    # `escala_kl` devolve eta tal que UM passo `eta*Delta` induz `kl_max`. Ele e
    # atribuido como learning_rate de um SGD(momentum=0.9, nesterov=True): em regime o
    # deslocamento e ate `eta*Delta/(1-mu)` = 10x isso, e a KL vai com o QUADRADO.
    # O baselines faz MomentumOptimizer(lr*(1-momentum), momentum) justamente por isso.

    # joga o momento fora - responde a pergunta, mas perde a reducao de variancia.
    # MEDIDO em GPU: 7,4x -> 3,8x. O momento amplifica ~2x, e nao e a causa.
    "sem_momento":           {"momento": 0.0, "kl_calibrado": False},
    # o conserto do baselines: desconta (1-mu) e mantem o momento. MEDIDO: leva a razao
    # a 0,2x - corrige DEMAIS. O (1-mu) supoe acumulo total (10x) e o acumulo real e ~2x.
    # `kl_calibrado`, que estima o fator por media movel, e a resposta certa.
    "momento_descontado":    {"descontar_momento": True, "kl_calibrado": False},

    # ------------------------------------------- o suspeito numero dois: o clipnorm
    # `max_grad_norm=0.5` vem do PPO e o Keras clipa POR VARIAVEL, dentro do
    # apply_gradients - sobre a direcao ja pre-condicionada. No baselines o clip nunca
    # toca a direcao natural.
    #
    # MEDIDO, e ao contrario do que se esperava: tirar o clip PIORA a razao (7,4x -> 15,3x
    # com momento; 3,8x -> 12,9x sem). Ele nao era a causa do estouro - era um FREIO
    # acidental, que encurtava a direcao e derrubava a KL junto. O problema dele e outro:
    # encurta de forma desigual entre camadas, desfazendo em silencio a razao de ser do
    # K-FAC, e faz `kl_max` significar coisas diferentes conforme a norma da direcao.
    "sem_clip":              {"max_grad_norm": 0.0, "kl_calibrado": False},
    "sem_momento_sem_clip":  {"momento": 0.0, "max_grad_norm": 0.0,
                              "kl_calibrado": False},

    # ------------------------------------------------ o alvo de KL do paper de verdade
    # Wu et al. usam 0,001-0,002; aqui `kl_max` e 1,5e-2, uma regiao 7-15x mais larga.
    # O `98_acktr_kl_nominal` media isso com a calibracao ligada e foi aposentado: era
    # exatamente este par de chaves, e o braco abaixo o substitui. Aqui a calibracao
    # esta desligada, e junto com o conserto do momento - que e o que o baselines roda.
    "kl_do_paper":             {"kl_max": 2e-3, "kl_calibrado": False},
    "kl_do_paper_descontado":  {"kl_max": 2e-3, "descontar_momento": True,
                                "kl_calibrado": False},

    # ------------------------------------------- o PISO da KL, que e o achado real
    # Com 300 atualizacoes, `controle` (kl_max=1,5e-2) entrega KL 0,01866 e
    # `kl_do_paper` (kl_max=2e-3) entrega 0,01848. Pedidos que diferem 7,5x, entregas
    # que diferem 1%. A KL entregue NAO responde ao alvo: e um PISO, nao um ganho.
    #



    # o de hoje, com a calibracao desligada. MEDIDO: 7,4x em GPU (15,3x na CPU do
    # assistente - a diferenca entre plataformas e do tamanho do efeito medido, que e o
    # mesmo fenomeno que o docstring do acktr.py ja registrava)
    "controle": {"kl_calibrado": False},

    # =============================================================== BRACOS DE TREINO
    # Daqui para baixo a calibracao fica LIGADA e a celula de diagnostico pula todos.
    # Nao sao perguntas sobre de onde vem o estouro da KL - sao perguntas sobre score.

    # ----------------------------------------- a regressao do rollout, de frente
    # `A2CConfig.rollout` foi de 16 para 5 em 21/08, um dia DEPOIS das tres sementes
    # gravadas de `acktr/resnet_small`, e o `ACKTRConfig` herdava o campo. As tres
    # rodaram com 16; a execucao do ACEKTR de 01/09, com 5. A restauracao (`rollout=16`
    # declarado no `ACKTRConfig`) veio de um argumento mecanico mais duas execucoes
    # confundidas - este braco e o teste de UMA variavel que faltava.
    #
    # A conta: com `gamma*lambda = 0,995*0,95 = 0,945`, a fracao do peso do GAE que sobra
    # no bootstrap `V(s_{t+T})` e `0,945^T` - 76% com T=5, 40% com T=16. Enquanto o
    # shaping segura a recompensa densa isso nao importa; depois de `shaping_frac`
    # (1,25 M de 5 M) a unica recompensa e comida e morte.
    #
    # PREVISAO: fecha na casa dos 70, nao dos 90. Se fechar nos 90, a restauracao do
    # rollout nao explica o que aconteceu com o ACEKTR e a leitura tem que ser refeita.
    "rollout5": {"rollout": 5},

    # ------------------------------- a calibracao acordando mais cedo, e a atribuicao
    # `_fator_kl` e uma media movel com `kl_cal_ema=0,98`: constante de tempo de ~50
    # atualizacoes num orcamento de 610. Partindo de 1,0 quando o fator verdadeiro e
    # 15-25, ela gasta ~8% do treino com o alvo efetivo ate 20x maior que o pedido -
    # exatamente quando a politica ainda e aleatoria.
    #
    # MEDIDO em 96 ambientes, mesma semente: com a EMA crua o fator ainda marcava 1,10 na
    # DECIMA atualizacao (ou seja, nao tinha comecado a corrigir) enquanto a entropia ja
    # havia caido de 1,06 para 0,29; por volta da 45a a politica estava morta (entropia
    # 0,0001, eta colado no teto). Com a media debiasada e prior 15, o fator assenta em
    # ~5 na quinta e a entropia segura em 0,22 ate a 50a.
    #
    # Os tres bracos separam DUAS mudancas que andam juntas no default do ACEKTR:
    "calibrado_v1":            {},                       # o ACKTR das 3 sementes gravadas
    "calibrado_debias":        {"kl_cal_debias": True,   # debias + prior medido
                                "kl_fator_inicial": 15.0},
    "calibrado_debias_prior1": {"kl_cal_debias": True,   # so o debias, sem o prior
                                "kl_fator_inicial": 1.0},
    # Se `calibrado_debias_prior1` ja recupera o ganho, o prior e cosmetico e o que
    # importava era a media nao levar 50 atualizacoes para acordar. Se so
    # `calibrado_debias` recupera, o estrago acontece nas PRIMEIRAS atualizacoes e nem o
    # debias chega a tempo - conclusoes diferentes, um braco de distancia.

    # ============================================ A EXECUCAO UNICA (o padrao do dropdown)
    # Tudo o que se sustenta, junto. E a lista do que ficou de FORA e metade do valor
    # deste braco, entao ela esta escrita abaixo em vez de ser sobreentendida.
    #
    # DENTRO:
    #   * `rollout = 16`, que nao aparece aqui porque virou o default do `ACKTRConfig`.
    #     E a restauracao: as tres sementes gravadas rodaram com 16, o 5 entrou herdado
    #     do `A2CConfig` em 21/08 e nao reproduz resultado nenhum do repositorio.
    #   * `kl_cal_debias` + `kl_fator_inicial = 15`. A media da calibracao tem constante
    #     de tempo de ~50 atualizacoes num orcamento de 610: partindo de 1,0 quando o
    #     fator real e 15-25, ela gasta 8% do treino pedindo um alvo ate 20x maior que o
    #     que quer. Medido em 96 ambientes: com a EMA crua o fator ainda marcava 1,10 na
    #     decima atualizacao enquanto a entropia caia de 1,06 para 0,29, e por volta da
    #     45a a politica estava morta (entropia 0,0001, eta colado no teto). Com o debias
    #     e o prior, o fator assenta em ~5 na quinta e a entropia segura em 0,22 ate a 50a.
    #
    # FORA, e por que:
    #   * `eval_every_steps = 125_000` (40 avaliacoes em vez de 20). Esteve dentro e saiu.
    #     Ele nao gasta orcamento - `avaliar()` roda num `VecSnake` proprio e nao mexe no
    #     `global_step` - e adensar a amostragem acha um pico melhor de verdade, porque com
    #     1.000 episodios o erro padrao da avaliacao e ~0,7 ponto enquanto a
    #     nao-monotonicidade real chega a 20. Mas ele so melhora o `melhor`, e quem entra
    #     na arena e o `last`. MEDIDO nos registros: na execucao local do ACEKTR os
    #     intervalos que contem uma avaliacao custam 2,03 s/iteracao contra 0,53 s/iteracao
    #     dos que nao contem - a avaliacao e ~30-40% do wall-clock. Dobrar isso e trocar
    #     ~8 minutos de uma execucao de 24 por um numero que nao entra na curva oficial.
    #   * `max_grad_norm = 0`. E a distorcao conhecida que sobrou - o Keras clipa POR
    #     VARIAVEL sobre a direcao ja pre-condicionada, e ~30% das variaveis batem no
    #     teto, o que desfaz em silencio a razao de ser do K-FAC. Mas o braco `sem_clip`
    #     mediu o oposto do esperado: tirar o clip PIORA a razao da KL (7,4x -> 15,3x) e
    #     satura eta no teto do `lr`. Ele nao era so uma distorcao, era tambem um freio.
    #     Trocar `clipnorm` por `global_clipnorm` (que preserva a direcao) e o conserto
    #     certo, mas o limiar teria que ser recalibrado e ninguem mediu qual. Um palpite
    #     nao entra numa execucao unica.
    #   * `kl_max` maior. A evidencia so vai ate aqui: 0,002 deu 72,50 e 0,015 deu 89,78.
    #     Extrapolar seria tentador, mas a execucao do ACEKTR fechou a porta - ela
    #     acumulou `Sum sqrt(KL)` de 202 contra 57-73 do ACKTR e chegou 20 pontos abaixo.
    #     Movimento nao e o gargalo; direcao e.
    #   * `ent_coef_start` maior. A entropia cai para ~0,08 em 7% do treino em TODAS as
    #     execucoes, e isso e suspeito - mas o debias existe justamente para segurar essa
    #     queda. Mexer nos dois ao mesmo tempo tornaria o resultado inatribuivel.
    #   * `shaping_frac` maior. Adiar o fim do shaping so move o penhasco de lugar, e o
    #     shaping potencial decair a zero e o que garante que a politica otima final seja
    #     a do problema de verdade.
    #
    # O que este braco NAO e: uma aposta. Ele e a uniao do que tem medicao, e a razao de
    # a lista ser curta e que so tres coisas tem.
    "definitiva": {"kl_cal_debias": True, "kl_fator_inicial": 15.0},
}

#: Os que a celula de diagnostico da KL pula. Ver o comentario la.
BRACOS_SO_TREINO = ("rollout5", "calibrado_v1", "calibrado_debias",
                    "calibrado_debias_prior1", "definitiva")

print(f"braco: {BRACO}  (o padrao e o 08_acktr; aqui se testa de onde vem o estouro)")
for _k, _v in sorted(BRACOS[BRACO].items()) or [("(nada)", "= o 08_acktr, pareado")]:
    print(f"   {_k} = {_v!r}")
print(f"   rollout = {ACKTRConfig.rollout}  (default restaurado; era 5 ate 01/09)")

"""


# ---------------------------------------------------------------------------------
# LBC — a populacao. O `10_lbc` mede o algoritmo; este mede se a POPULACAO vale o que
# custa, e com que eixo de `H`. Ver `docs/LBC.md` §2.12.
BRACOS_LBC = [
    "epocas2_mabs4_sem_cobertura", "cobertura_25_epocas2_mabs4", "cobertura_25_epocas2", "cobertura_25_epocas1", "cobertura_25_kl_curto",
    "epocas2_sem_cobertura",
    "cobertura_25", "cobertura_50", "rho2", "rho4", "cobertura_e_rho",
    "fiel_ao_paper", "H1_troncos_livres", "H2_novidade", "H3_populacao_de_bandits",
    "bala_de_prata", "bala_lr_menor", "bala_lote_grande", "bala_sem_concentracao",
    "bala_kl_medio", "bala_aleatoria", "membro_morto", "pop1",
]

#: O `cobertura_25_epocas2_mabs4` e a melhor configuracao medida com tres sementes do
#: repositorio (mediana 46,16, piso 23,45, dp 15,42). Este braco SUBTRAI dela o unico
#: componente que teve a forma forte refutada -- o piso de cobertura, que e desvio nosso e nao
#: controla a variavel que preve. Empate = codigo a menos e mais fidelidade ao paper.
#: Ver `docs/LBC.md` 2.19.
BRACO_PADRAO_LBC = "epocas2_mabs4_sem_cobertura"

_PRE_CFG_LBC = """BRACOS = {
    # =====================================================================
    # =====================================================================
    # A SUBTRACAO. O piso de cobertura ganha o lugar dele ou sai. Ver `docs/LBC.md` 2.19.
    # =====================================================================
    #
    # Tres grupos de tres sementes, cada um mudando UMA coisa em relacao ao anterior:
    #
    #   grupo      sementes                mediana  media    dp  minimo  maximo  caiu(pico->fim)
    #   ep4        16,47 / 46,63 / 15,89     16,47  26,33  17,58   15,89   46,63  -28,3 -9,4 -12,7
    #   epocas2    27,33 / 57,67 / 15,34     27,33  33,45  21,82   15,34   57,67    0,0  0,0  -9,3
    #   mabs4      46,16 / 52,88 / 23,45     46,16  40,83  15,42   23,45   52,88   -1,2 -2,1  -3,1
    #
    # O `mabs4` cumpriu a previsao de bancada da 2.15 no alvo exato. `cobT` por quinto, mesma
    # semente, so o meta-controlador mudando:
    #
    #   epocas2 seed2:  0,13  0,53  0,07  0,00  0,00   travou em pi0 aos 2,5 M, nunca voltou
    #   mabs4   seed2:  0,00  0,07  0,47  0,93  1,00   travou, DESTRAVOU, convergiu para o alvo
    #
    # Fome da seed2: 0,852 -> 0,274. O pareado nao e significativo (+18,83 / -4,79 / +8,12,
    # media +7,39, dp 11,83, t ~ 1,08), mas o pareado e a lente errada: piso subiu 15,3 -> 23,5,
    # mediana 27,3 -> 46,2, dp caiu 21,8 -> 15,4 e o TETO caiu 57,7 -> 52,9. E intervencao de
    # VARIANCIA, nao de desempenho -- exatamente o que "11/12 x 12/12" afirma, e o que tres
    # amostras pareadas nao detectam.
    #
    # E o ganho NAO vem da discordancia: `mab_discordancia` mediana 0,005. Os quatro membros
    # sao quase clones. O que ajuda e a media de quatro estimativas com janelas de 128 a 32
    # alisando o UCB para ele nao se comprometer cedo -- o conjunto nao acha o braco certo mais
    # rapido, ele demora mais para descartar o certo.
    #
    # AGORA A SUBTRACAO. O `mabs4` carrega tres componentes e um deles teve a forma forte
    # REFUTADA na 2.18: o piso de cobertura. A seed2 do `epocas2` tinha `cobL = 0,56` -- mais
    # da metade dos ambientes cobrindo `pi_alvo` -- e morreu de fome em 85% dos episodios. Quem
    # preve o score nas doze execucoes e o `cobT`, que o piso nao controla (Spearman +0,78).
    # E o piso e desvio NOSSO em relacao ao paper.
    #
    # Se este braco empatar com o `mabs4`, o piso sai: codigo a menos E mais fidelidade ao LBC
    # do paper. Se ficar abaixo, o piso ganhou o lugar com evidencia em vez da correlacao de
    # oito pontos que o originou. Subtrair e mais forte que somar -- nas duas saidas se aprende.
    #
    # ATRIBUICAO: controle = as tres sementes do `cobertura_25_epocas2_mabs4`, mesmo `epochs`,
    # mesmo `n_bandits`. Este braco tira `cobertura_alvo` e nada mais.
    #
    # E NAO PERSIGA OS 61,35 DA `bala_de_prata`: e n=1, esta no topo exato da banda historica,
    # e veio de OUTRO codigo -- foi medida com o freio de KL quebrado, que lhe dava 60,2
    # atualizacoes por iteracao por acidente. O grupo `ep4` acima E a `bala_de_prata` sob o
    # codigo atual, e deu 16,47 / 46,63 / 15,89. Boa parte dos 61,35 era o corte acidental do
    # freio, que as `epochs=2` repoem de proposito. A referencia precisa do mesmo n que o
    # candidato, e nao tem.
    "epocas2_mabs4_sem_cobertura": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "epochs": 2,
        "n_bandits": 4,
    },

    # =====================================================================
    # =====================================================================
    # O BANDIT TRAVADO NO BRACO ERRADO. Ver `docs/LBC.md` 2.18.
    # =====================================================================
    #
    # As tres sementes do `cobertura_25_epocas2`, pareadas com o controle de `epochs=4`:
    #
    #   seed0: 16,47 -> 27,33 (+10,86)   seed1: 46,63 -> 57,67 (+11,04)
    #   seed2: 15,89 -> 15,34 (-0,56)
    #   Delta media +7,12  dp 6,65  t ~ 1,85 com 3 pares  sinal consistente: NAO
    #
    # NAO esta confirmado, e a seed2 e a razao. Ela falha do mesmo jeito nas duas condicoes,
    # e nao e saturacao -- os indicadores de saturacao dela sao IDENTICOS aos da seed0, que
    # marcou 12 pontos a mais:
    #
    #                 score  cobT  cobL   fome  H_fim  ec_no_teto  clipfrac
    #     seed1       57,67  0,95  0,79  0,218  0,152         10%     0,255
    #     seed0       27,33  0,92  0,67  0,145  0,103         86%     0,339
    #     seed2       15,34  0,14  0,56  0,852  0,092         86%     0,340
    #
    # O que separa a seed0 da seed2 e `cobT`. Rastreando o braco de topo por quinto do treino:
    #
    #     seed0:  0,60  1,00  1,00  1,00  1,00     (achou pi_alvo e ficou)
    #     seed2:  0,13  0,53  0,07  0,00  0,00     (foi para pi0 em 2,5 M e nunca voltou)
    #
    # Sao DUAS falhas dissociaveis e as `epochs=2` so tocam numa. Saturacao: consertada nas
    # tres. Bandit travado: intocada, e na seed2 ela domina.
    #
    # E o piso de cobertura, na forma forte, esta REFUTADO: a seed2 tinha `cobL = 0,56`, mais
    # da metade dos ambientes se comportando como `pi_alvo`, e morreu de fome em 85% dos
    # episodios. Nas doze execucoes quem preve o score nao e o `cobL` que o piso controla --
    # e o `cobT` que ele NAO controla (Spearman +0,78 contra o score). A intervencao da 2.16
    # foi apontada para a variavel que dava para mexer, nao para a que preve.
    #
    # ESTE BRACO TEM UMA PREVISAO REGISTRADA DE ANTES. A 2.15 mediu em bancada, antes de
    # qualquer execucao: com tres bracos quase empatados e 12 sementes, o bandit unico trava
    # no braco errado em 1 delas e o conjunto de quatro em NENHUMA (11/12 x 12/12). Foi por
    # isso que o `PopulacaoDeBandits` entrou no codigo. Acabamos de observar esse evento de
    # 1-em-12, e ele custou 42 pontos.
    #
    # O `n_bandits` nunca rodou por cima do estimador de KL corrigido: a unica execucao com
    # quatro bandits foi o `fiel_ao_paper` (1,58), que trazia junto o KL de 2,08e5, os troncos
    # livres e o eixo de novidade -- ininterpretavel.
    #
    # ATRIBUICAO: o grupo de controle JA EXISTE -- as tres sementes do `cobertura_25_epocas2`,
    # mesmo codigo, mesmo `epochs`. Este braco muda `n_bandits` e nada mais.
    #
    # As `epochs=2` ficam apesar de nao confirmadas: nas duas sementes em que a saturacao era
    # o gargalo elas a removeram de forma mecanicamente legivel, e na terceira nao custaram
    # nada. Se a seed2 continuar em 15 com quatro bandits, o que cai nao e `epochs` -- e a
    # tese de que o meta-controlador e salvavel neste dominio, e a linha da arena passa a ser
    # a variancia (15 a 62 pontos com a MESMA configuracao e o MESMO codigo), que e um
    # resultado sobre o algoritmo e nao uma derrota de engenharia.
    "cobertura_25_epocas2_mabs4": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
        "epochs": 2,
        "n_bandits": 4,
    },

    # =====================================================================
    # =====================================================================
    # O FREIO QUEBRADO ERA ESTRUTURAL. Ver `docs/LBC.md` 2.17.
    # =====================================================================
    #
    # As tres sementes do `cobertura_25` deram 16,47 / 46,63 / 15,89 -- mediana 16,5, abaixo
    # da banda historica [24,8 - 61,4]. E o teste NAO responde a pergunta que fazia, porque
    # eu embarquei DUAS mudancas no mesmo pacote: o piso de cobertura e a correcao do
    # estimador de KL. Foi exatamente o erro que eu tinha acabado de dizer para nao cometer.
    #
    # Mas o que as tres compraram e melhor que o que iam comprar: uma comparacao CONTROLADA
    # do orcamento de gradiente, contra a `bala_de_prata` (61,35), com a curva de fome nova
    # mostrando o mecanismo passo a passo.
    #
    #   execucao          upd/it   clipfrac  ent_coef no teto  H_alvo fim   score
    #   bala_de_prata       60,2      0,17         3%             0,159     61,35
    #   cobertura_25 s1    125,5      0,35        39%             0,140     46,63
    #   cobertura_25 s0    124,8      0,33        70%             0,091     16,47
    #   cobertura_25 s2    128,0      0,43        78%             0,032     15,89
    #
    # A cadeia inteira, e cada elo esta medido:
    #
    #   o KL corrigido para de disparar por engano  ->  upd/it 60 vira 125
    #   ->  a politica anda longe de onde o lote foi coletado (clipfrac 0,17 -> 0,33-0,43)
    #   ->  a entropia desaba PASSANDO do teto da realimentacao (`ent_coef` pregado em 0,15
    #       em 70-78% das iteracoes, e mesmo assim H_alvo cai abaixo do `ent_alvo` de 0,10)
    #   ->  a politica avaliada satura  ->  atrator de fome  ->  o score DESABA
    #
    # E o colapso e visivel na curva pela primeira vez, porque `eval_fim_fome` passou a ser
    # logado. Na seed0: pico de 44,8 em 1,8 M com fome 0,02, e dali a fome sobe 0,25 (3,0 M)
    # -> 0,64 (3,5 M) -> 0,76 (4,0 M) enquanto o score cai para 16,5. Nao e undertraining.
    # E overtraining com colapso, e ele comeca depois do pico.
    #
    # Ou seja: o freio quebrado era ESTRUTURAL. Ele disparava pelo motivo errado e cortava a
    # atualizacao pelo motivo certo. Consertar o instrumento sem repor a funcao dele foi o
    # que quebrou as tres execucoes.
    #
    # Isto tambem fecha a §2.16: `r(score, atualizacoes) = -0,40` deixou de ser correlacao
    # entre execucoes heterogeneas e virou comparacao controlada. Mais gradiente sobre o
    # MESMO lote e ativamente nocivo aqui, e agora se sabe por onde ele faz o estrago.
    #
    # A REPOSICAO. O que falhou foi o quanto a politica anda para longe do lote que a
    # coletou. Entao o corte volta como ORCAMENTO DECLARADO, e nao como efeito colateral de
    # um estimador enviesado: `epochs` 4 -> 2 da 64 atualizacoes de teto, ao lado das 60,2
    # que a `bala_de_prata` de fato recebeu. Determinstico, sem estimador e sem malha de
    # controle no meio.
    #
    # E nao e uma concessao ao contrato de orcamento -- e um passo na direcao do paper. O
    # `docs/ORCAMENTO_DE_GRADIENTE.md` manda "declarar e estreitar", e a linhagem do LBC e
    # o IMPALA, que faz UM passe por rollout. Quatro epocas sempre foram o desvio; duas sao
    # menos desvio que quatro.
    #
    # ATRIBUICAO: o grupo de controle JA EXISTE -- as tres sementes acima, mesma
    # configuracao, mesmo codigo, 125 upd/it. Este braco muda `epochs` e nada mais.
    "cobertura_25_epocas2": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
        "epochs": 2,
    },

    # O IMPALA ao pe da letra: um passe por rollout, 32 atualizacoes.
    #
    # REVISADO depois das duas sementes do `epocas2` (§2.18): as `epochs=2` gastam 4.914
    # atualizacoes totais e a `bala_de_prata` gastava 4.636 -- o orcamento total EMPATOU, e as
    # duas curvas ainda subiam no apito. Cortar para uma epoca corta o total pela METADE, para
    # baixo do ponto que acabou de funcionar. O eixo nao e "menos reuso e sempre melhor", e
    # "reuso alto satura", e esse limite ja foi encontrado. Este braco virou verificacao do
    # outro lado do vale -- se ele piorar, confirma que o ponto bom e aqui -- e NAO e
    # prioridade. A prioridade e a seed2 do padrao.
    "cobertura_25_epocas1": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
        "epochs": 1,
    },

    # A alternativa adaptativa: manter as 4 epocas e apertar o freio ate ele cortar na taxa
    # que a `bala_de_prata` cortava. O k3 sob `mu` inflava o KL cerca de 4x nas entropias
    # dessas execucoes (bancada na §2.16), entao 0,03/4 ~ 0,0075 reproduz o ponto de corte
    # antigo com o numero certo. Fica como sibling, e nao como padrao, porque reamarra o
    # corte a uma quantidade que se move com a saturacao -- que e o que deu errado antes.
    "cobertura_25_kl_curto": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
        "target_kl": 0.0075,
    },

    # O contrafactual que separa cobertura de epocas de vez: `epochs=2` SEM o piso. Se este
    # empatar com o `cobertura_25_epocas2`, o piso de cobertura nao fez nada e a §2.16
    # estava medindo a variavel errada; se ficar abaixo, o piso vale.
    "epocas2_sem_cobertura": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "epochs": 2,
    },

    # =====================================================================
    # =====================================================================
    # A COBERTURA -- a unica variavel que a auditoria das oito execucoes encontrou.
    # =====================================================================
    #
    # Oito execucoes, mesma arena, mesma semente na maioria: 61,35 / 43,33 / 42,77 / 38,82
    # / 28,53 / 24,82 / 1,58 / 0,57. Duas delas sao a MESMA configuracao e a MESMA semente
    # e diferem por 36,5 pontos. Passamos cinco iteracoes ajustando botoes dentro dessa
    # banda de ruido. Entao paramos e auditamos as oito de uma vez, procurando o que
    # separa as boas das ruins -- nao o que a teoria diz que deveria separar.
    #
    #   execucao                             score    fome    cob     upd
    #   conc49_bala_de_prata                 61,35   0,003   0,95   4.636
    #   conc100_bala_de_platina              43,33   0,149   0,39   4.355
    #   H_shaping                            42,77   0,104   0,92   2.470
    #   resnet_small (a primeira corrigida)  38,82   0,049   0,96     938
    #   bala_de_ouro                         28,53   0,206   0,04   9.611
    #   conc49_bala_de_prata_antigo          24,82   0,652   0,23   4.205
    #   fiel_ao_paper                         1,58   0,998   0,00   3.400
    #   antes_das_correcoes                   0,57   1,000   0,19   9.856
    #
    #   r(score, fome)  = -0,94      r(score, cobertura) = +0,77
    #   r(fome, cob)    = -0,73      r(score, ATUALIZACOES) = -0,40
    #
    # `cob` e a fracao de iteracoes em que o braco de topo do bandit tinha `omega`
    # concentrado na politica AVALIADA. As quatro de cobertura alta sao as quatro melhores,
    # todas com fome <= 0,15; as de cobertura baixa sao as quatro piores, duas delas com
    # 100% de fome. E a tese do ORCAMENTO DE GRADIENTE, que eu defendi por tres iteracoes,
    # esta MORTA: a correlacao com `atualizacoes` e NEGATIVA, e quem a matou foi a propria
    # `bala_de_ouro` do Victor -- 9.611 atualizacoes, o maior orcamento da tabela, 28,53.
    #
    # O MECANISMO ja estava escrito no docstring do `vtrace`, antes de alguem precisar
    # dele. Com `rho_barra = 1` -- o valor usado nas OITO execucoes -- o critico do V-trace
    # converge para o valor da politica de COMPORTAMENTO, nao da alvo. Enquanto
    # `mu ~= pi_alvo` isso da na mesma. Quando o bandit vai para `omega ~= pi2`, o critico
    # de `pi_alvo` passa a avaliar OUTRA politica: `pi_alvo` deriva para o atrator de andar
    # em circulo e NADA no alvo de valor sabe que isso e ruim, porque a punicao de fome
    # mora em estados que o comportamento nunca visita. E exatamente por isso que o PPO
    # nunca cai nele -- sendo on-policy, a cobertura e 100% por construcao.
    #
    # As duas correcoes abaixo atacam o mesmo mecanismo por lados opostos, e sao
    # independentes: uma muda QUEM se visita, a outra muda O QUE o critico estima.

    # (A) PISO DE COBERTURA. Uma fracao dos ambientes usa sempre `omega` concentrado na
    #     avaliada; a faixa de `tau` que o bandit escolheu e MANTIDA, so o padrao de
    #     `omega` e trocado. O meta-controlador segue livre nos outros 75%.
    #
    #     Por que isto e um desvio honesto e nao um sequestro do algoritmo: o paper nao
    #     avalia uma politica so -- todas as `N` importam. A arena avalia `pi_alvo` e e ela
    #     que entra na tabela. Essa assimetria e NOSSA, nao do LBC. Garantir cobertura do
    #     que se mede corrige o nosso protocolo de avaliacao, nao a escolha do bandit.
    #
    #     25% e o padrao porque as quatro boas execucoes ficaram entre 92% e 96% de
    #     cobertura EMERGENTE -- o piso nao precisa ser alto, precisa existir. `cobertura_50`
    #     mede se mais e melhor, ou se comeca a estrangular o espaco de comportamento.
    "cobertura_25": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
    },
    "cobertura_50": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.50,
    },

    # (B) `rho_barra` ACIMA DE 1. O parametro que literalmente decide se o critico de
    #     `pi_alvo` estima `pi_alvo` ou `mu`, e que nunca foi tocado em NENHUMA das oito
    #     execucoes. `rho_barra = 1` e o canonico do IMPALA e a escolha certa quando se
    #     quer o valor do comportamento; aqui nos queremos o da alvo.
    #
    #     O preco e variancia: `razao_truncada` ja marca 0,23 com o teto em 1, ou seja um
    #     quarto das amostras esta saturado, e soltar o teto solta essa variancia dentro do
    #     alvo de valor. Por isso dois niveis, e por isso `razao_truncada` e `ev` sao os
    #     numeros a olhar: se `ev` DESABAR, a variancia ganhou e o caminho e o (A).
    "rho2": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "rho_barra": 2.0,
    },
    "rho4": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "rho_barra": 4.0,
    },

    # (A)+(B). Existe para o caso de cada uma sozinha mover metade da agulha -- mas NAO
    # e o padrao, porque com as duas juntas nao ha atribuicao possivel, e porque a
    # amplitude entre sementes desta arena (36,5 pontos na MESMA configuracao) significa
    # que UM braco em TRES sementes vale mais que TRES bracos em uma semente. Rode
    # `cobertura_25` nas sementes 0, 1 e 2 antes de rodar qualquer outro daqui.
    "cobertura_e_rho": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "cobertura_alvo": 0.25,
        "rho_barra": 2.0,
    },

    # =====================================================================
    # =====================================================================
    # OS TRES DESVIOS DECLARADOS QUE NUNCA FORAM TESTADOS.
    # =====================================================================
    #
    # Seis execucoes depois, o quadro e este: 0,57 / 38,82 / 42,77 / 24,82 / 61,35 / 28,53.
    # As duas do meio, 24,82 e 61,35, sao a MESMA configuracao e a MESMA semente -- 36,5
    # pontos de amplitude, a maior do repositorio (o `RESULTADOS.md` mede 3,45 para o PPO
    # denso e 27,01 para o Rainbow, e essas sao entre sementes DIFERENTES). Todas as outras
    # caem dentro dessa banda. Ou seja: nenhum ajuste que fizemos ate aqui e distinguivel
    # de ruido, e o `RESULTADOS.md` ja listava `lbc/...: 1 de 3 -- faltam 2`.
    #
    # Entao paramos de ajustar botao e fomos atras do que o paper faz e nos NAO fazemos.
    # Eram tres desvios declarados em `docs/LBC.md` §2.1, §2.2 e §2.3, todos escritos com
    # uma justificativa e nenhum jamais medido.
    #
    # H1 -- TRONCO COMPARTILHADO (§2.1, a Assumption 1 do paper).
    #   O paper trata cada politica como um modelo inteiro e independente. Nos penduramos
    #   as tres num tronco so, alegando que tres redes triplicariam o custo por passo. O
    #   argumento tinha um furo: o contrato iguala passos de AMBIENTE, nao FLOPs -- e a
    #   execucao compartilhada gastou 1.073 s contra 2.689 s do PPO, sobrava folga. Enquanto
    #   isso o custo foi medido: as cabecas divergem ate 13,7 nats brigando pelo mesmo
    #   tronco, o KL por atualizacao sobe e o freio come metade do orcamento. Este e o
    #   suspeito numero um, e e o unico com evidencia medida a favor.
    #
    # H2 -- `RS` COMO SHAPING EM VEZ DE NOVIDADE (§2.2).
    #   No paper `h_i = (gamma_i, RS_i)` e o `RS` e o bonus INTRINSECO do NGU: novidade.
    #   Nos substituimos pelo coeficiente do shaping potencial, que e a coisa oposta --
    #   shaping empurra para a comida, novidade empurra para o que nao foi visto. A politica
    #   de "beta alto" nao ficava exploratoria, ficava guiada; a de beta zero nao ficava
    #   exploratoria, ficava cega, e foi a pi2 que morreu valendo 2,03 pontos com 99% de
    #   fome. Aqui o eixo e a novidade episodica de verdade, na forma tabular (contagem por
    #   celula, `1/sqrt(n)`) -- que e o que o k-NN do NGU aproxima quando o estado e imagem.
    #   CENTRADA: o bonus cru tem piso de ~0,68 medido, e um bonus positivo por passo que
    #   nao termina tornaria NAO terminar valioso, que e o mecanismo que matou a pi2.
    #
    # H3 -- UM BANDIT EM VEZ DE UMA POPULACAO (§4.2).
    #   O paper ensembla varios MABs com `c` diferentes e substitui membros periodicamente.
    #   Nos usamos um. A justificativa era que a janela deslizante ja bastava. Nao bastou: o
    #   que separou 61,35 de 24,82 foi QUAL BRACO o bandit fixou -- a boa em `w~pi1` (a
    #   politica avaliada), a ruim em `w~pi2` (outra). Um bandit so, com um `c` so, e ponto
    #   unico de falha; se prende no braco errado cedo, a execucao inteira treina a avaliada
    #   com dados de outra politica.
    #
    #   MEDIDO EM BANCADA, antes de gastar GPU: com 3 bracos quase empatados e 12 sementes,
    #   o bandit unico trava no braco errado em 1 delas e o conjunto em nenhuma (11/12 x
    #   12/12). Ja a nao-estacionariedade -- que e a justificativa que o PAPER da -- o
    #   conjunto nao resolve: 0,676 contra 0,673, empate, porque a janela deslizante do
    #   `BanditUCB` ja tratava isso e o argumento da §2.3 sobrevive. E a substituicao
    #   periodica do §4.2 PIORA (0,592), porque reciclar um membro joga fora a evidencia
    #   dele -- entra no codigo, entra desligada.
    #
    # TODOS mantem `lr_start = 1e-4`. O `bala_de_ouro` provou que baixar o passo para 3e-5
    # compra o orcamento cheio (38.429 atualizacoes) e perde o aprendizado (28,53, curva
    # ainda subindo devagar no ultimo passo). Se a H1 estiver certa, o orcamento volta
    # sozinho: sem tronco compartilhado nao ha conflito de gradiente para inflar o KL.
    "fiel_ao_paper": {
        "tronco_compartilhado": False,
        "betas": (0.3, 0.0, 0.1),
        "n_bandits": 4,
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
    },

    # ------------------------------------------------- uma hipotese de cada vez
    # Sobre a `bala_de_prata`, para que a atribuicao seja possivel. Rode o `fiel_ao_paper`
    # primeiro: se ele nao mover a agulha, os tres isolados tambem nao vao.
    "H1_troncos_livres": {
        "tronco_compartilhado": False,
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35), "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1, "concentracao_omega": 49.0,
    },
    "H2_novidade": {
        "betas": (0.3, 0.0, 0.1),
        "indice_alvo": 1, "concentracao_omega": 49.0,
    },
    "H3_populacao_de_bandits": {
        "n_bandits": 4,
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35), "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1, "concentracao_omega": 49.0,
    },

    # O BRACO PADRAO -- a bala de prata mais a correcao que o ensaio dela pediu.
    # =====================================================================
    #
    # O ensaio da `bala_de_prata` na configuracao real deu duas boas noticias e uma ma:
    #
    #   iter  score   upd  pol      kl   klmax    ent  H(mu)    div  acordo   pior   mist
    #      5   6.33   128    3  0.0149  0.0176  0.706  0.494   0.10   0.643   0.21   1.31
    #     10  15.10   128    1  0.0245  0.0315  0.379  0.399   0.75   0.436   1.00   1.08
    #     15  14.70    54    0  0.0253  0.0442  0.257  0.383   1.48   0.369   1.00   1.08
    #     30  13.58    42    0  0.0421  0.0645  0.155  0.401   3.45   0.326   1.00   0.94
    #
    # BOA 1: a populacao esta CURADA. `pior` = 1,00 do passo 10 em diante -- nenhuma
    #        cabeca morta, contra a pi2 do H_shaping que valia 2,03 pontos com 99% de
    #        fome. `mist` fica em torno de 1: misturar deixou de ser veneno.
    # BOA 2: a contabilidade por politica dobrou o orcamento: 25% -> 49%.
    # MA:    49% ainda e metade, e `pol` cai para ZERO ja no passo 15 -- as tres cabecas
    #        estouram o proprio KL dentro de toda atualizacao.
    #
    # Restam dois jeitos de fechar os 51% que faltam, e eles NAO sao equivalentes.
    #
    #   (a) passo menor  -> as 128 atualizacoes de minilote 512 cabem dentro do KL
    #   (b) lote maior   -> menos atualizacoes, cada uma com mais amostras
    #
    # O (b) parece de graca, porque o freio conta ATUALIZACOES e nao amostras: com
    # `minibatches=8` sao 32 atualizacoes de minilote 2.048, e 32 e menos que as ~62 que
    # o freio ja deixava passar -- ele deixaria de morder e a vazao bateria exatamente a
    # do PPO (305 x 32 x 2.048 = 20,0 M contra 19,6 M).
    #
    # So que o repositorio ja mediu esse trade, e ele NAO e de graca. O
    # `96_ppo_orcamento_esparso` processa 14,7 M amostras-gradiente em 2.400 atualizacoes
    # de lote 6.144 e marca 64,56; o `01_ppo` processa 19,6 M em 38.374 de lote 512 e
    # marca 81,51. Mesma ordem de amostras, 17 pontos de diferenca, e quem ganha e o lote
    # PEQUENO. Em bancada com o LBC, com as amostras-gradiente igualadas em 20,0 M:
    #
    #     minilote  128 -> score 14,56      minilote  512 -> 9,16      minilote 1.024 -> 7,19
    #
    # Entao o padrao e (a): `lr_start` 1e-4 -> 7e-5. Passo menor por atualizacao, mesmo
    # minilote de 512, e a aposta e que as 128 caibam. E a mesma resposta que ja tinha
    # funcionado uma vez: em bancada, `lr` 3e-4 dava 15 atualizacoes por iteracao e score
    # 9,23; `lr` 1e-4 dava 125 e score 10,70. Passo menor comprou passos.
    #
    # `bala_lote_grande` fica na lista como o (b), para a comparacao existir de verdade.
    "bala_lr_menor": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "lr_start": 7e-5,
        "lr_end": 2e-5,
    },

    # O caminho (b): mesma vazao de amostras, um quarto das atualizacoes. Roda se o
    # ensaio do `bala_lr_menor` mostrar que nem com passo menor as 128 cabem -- ai lote
    # grande deixa de ser escolha e vira a unica saida.
    "bala_lote_grande": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "minibatches": 8,
    },

    # =====================================================================
    # A BALA DE PRATA -- as tres correcoes que sairam da autopsia do H_shaping.
    # Medicoes em `docs/LBC.md` 2.13.
    # =====================================================================
    #
    # (1) POPULACAO COMPETENTE. O H_shaping deu a pi2 `gamma=0.999` e shaping ZERO, na
    #     ideia de que ela seria a membro "paciente". Jogando sozinha, gulosa, ela fez
    #     2,03 pontos com 99% de fome: aprendeu a andar em circulo. Com gamma=0.999 e
    #     nenhum sinal denso para achar comida, nao terminar VALE MAIS que jogar --
    #     colisao custa -1 agora, fome custa -0,5 daqui a mil passos, descontado para
    #     -0,18. Ela nao era "paciente competente", era uma politica que desistiu.
    #     E sob omega quase uniforme ela assinava um terco de cada acao.
    #     Correcao: shaping nunca zero (0,35 ate 70% do orcamento) e gamma 0,997.
    #
    # (2) O BANDIT PODE FINALMENTE DIZER "SO pi_i". O padrao concentrado e uma
    #     Dirichlet(1 + c*e_i); com c=9 a media e (0,083 / 0,833 / 0,083) -- o braco MAIS
    #     concentrado que existe ainda mistura 16,7% das outras duas. Com uma delas
    #     valendo 2 pontos, isso e veneno. O paper diz que omega one-hot recupera o
    #     Agent57 como caso especial; aqui esse caso era inatingivel. Medido no modelo
    #     treinado: c=9 rende 26,7 e c=49 rende 31,6.
    #
    # (3) O KL E COBRADO DE QUEM O GASTOU (`kl_por_politica`, ja o padrao). Antes o KL
    #     era a media sobre as tres e estoura-lo abortava a atualizacao INTEIRA -- a
    #     avaliada perdia o passo por causa da vizinha agitada. Duas execucoes seguidas
    #     terminaram com 9% e 25% do orcamento de gradiente do PPO.
    #
    # O que amarra os tres: divergencia_populacao chegou a 13,8 nats no H_shaping, quase
    # toda ela produzida pela membro morta. Tres objetivos irreconciliaveis num tronco
    # compartilhado significam KL subindo rapido, freio disparando cedo e treino pela
    # metade. Consertar a populacao E consertar o orcamento.
    "bala_de_prata": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
    },

    # ------------------------------------------- atribuicao: uma correcao de cada vez
    # sem (2): mesma populacao, mas o bandit volta a nao conseguir concentrar
    "bala_sem_concentracao": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
    },

    # sem (3): o KL volta a ser a media, e uma cabeca agitada volta a abortar o treino
    # de todas. E o braco que mede quanto a contabilidade do freio custava.
    "bala_kl_medio": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "kl_por_politica": False,
    },

    # ------------------------------------------------ as ablacoes da Fig. 5 do paper
    # Mesmo espaco de comportamento, escolhido no sorteio. Se empatar com a bala, a
    # parte *learnable* do LBC nao fez nada neste dominio -- e isso e um resultado.
    "bala_aleatoria": {
        "gammas": (0.99, 0.995, 0.997),
        "shapings": (1.0, 0.5, 0.35),
        "shaping_fracs": (1.0, 0.25, 0.7),
        "indice_alvo": 1,
        "concentracao_omega": 49.0,
        "selecao": "aleatoria",
    },

    # O controle de cima: a populacao do H_shaping, com a membro morta, rodando sob o
    # codigo atual. Ja existe na arena como
    # `lbc/resnet_small+H_shaping_H_shaping/seed0` (42,77) -- rode de novo so se quiser
    # o controle com os instrumentos novos e a contabilidade nova do KL.
    "membro_morto": {
        "gammas": (0.99, 0.995, 0.999),
        "shapings": (1.0, 0.5, 0.0),
        "shaping_fracs": (1.0, 0.25, 0.0),
        "indice_alvo": 1,
    },

    # "Reducing H" da Fig. 5 no extremo: populacao de UMA, o comportamento vem so de
    # psi. E o piso -- e e literalmente o que o bandit escolheu sozinho nas duas
    # execucoes anteriores ("tau alto, omega ~= pi1", 96% e 92% das iteracoes).
    "pop1": {"n_politicas": 1, "gammas": (0.995,), "indice_alvo": 0},
}
print(f"braco: {BRACO}  (o controle e o 10_lbc, na MESMA semente)")
for _k, _v in sorted(BRACOS[BRACO].items()):
    print(f"   {_k} = {_v!r}")

"""


BRACOS_OURO = [
    "bala_de_ouro",
]

BRACO_PADRAO_OURO = "bala_de_ouro"

_PRE_CFG_OURO = """BRACOS = {
    # =====================================================================
    # A BALA DE OURO -- Otimizacao para atingir 90+
    # =====================================================================
    # 1. Alvo paciente (gamma=0.999) para ver o final do jogo
    # 2. Shaping de 0.25 durando 80% do treino, para nao morrer de fome
    # 3. Entropia relaxada (0.05) para permitir determinismo no end-game
    "bala_de_ouro": {
        "gammas": (0.99, 0.995, 0.999),
        "shapings": (1.0, 0.5, 0.25),
        "shaping_fracs": (1.0, 0.25, 0.8),
        "indice_alvo": 2,
        "concentracao_omega": 49.0,
        "lr_start": 7e-5,
        "lr_end": 2e-5,
        "ent_alvo": 0.05,
    },
}
print(f"braco: {BRACO}  (configuracao otimizada 90+)")
for _k, _v in sorted(BRACOS[BRACO].items()):
    print(f"   {_k} = {_v!r}")

"""

PRE_CFG_MEME = """# ---------------------------------------------------------------- os tres botoes
# Os padroes SAO os do paper. Mexer em qualquer um deles marca a variante sozinho
# (`nfnet_small+gmax0.995`, `+eps0.01`, `+spi10`), entao um braco de diagnostico nunca
# divide uma linha da arena com o braco fiel. Ver `docs/MEME.md` 8.
GAMMA_MAX = 0.9997      # @param [0.9997, 0.995, 0.99] {type:"raw"}
EPSILON_ACAO = 0.0001   # @param [0.0001, 0.01, 0.05] {type:"raw"}
SPI = 6.0               # @param [6.0, 3.0, 10.0] {type:"raw"}

"""
# ---------------------------------------------------------------------------------
# DreamerV3 — §7 do `docs/DREAMERV3.md`. Como o `92`, estes braços **acrescentam**
# fidelidade ao padrão: o `09_dreamerv3` já é a versão com os seis desvios corrigidos
# (36,98 → 64,37), e o que sobra são quatro itens do paper que ficaram de fora, mais
# dois eixos de orçamento que a curva pede.
# ---------------------------------------------------------------------------------
BRACOS_DREAMER = [
    # os quatro do paper, juntos e um a um
    "fiel_ao_paper", "clip1000", "latente32x32", "normas_do_paper",
    # os dois eixos de orçamento, que são desvio declarado e não descuido
    "razao32", "janela64",
]

#: O braço pré-selecionado. Aqui não há "só rodar" — o agente oficial é o `09_dreamerv3`,
#: e este notebook é o menu. Vem em `fiel_ao_paper` porque a pergunta que interessa é se
#: os quatro **juntos** movem a curva; as isolações existem para atribuir depois.
BRACO_PADRAO_DREAMER = "fiel_ao_paper"

_PRE_CFG_DREAMER = """BRACOS = {
    # ---------------------------------------------------------- os quatro juntos
    "fiel_ao_paper": {"max_grad_norm_modelo": 1000.0, "preset": "dreamer_small_32x32",
                      "norma": "camada", "pre_gru_normalizado": True},

    # ------------------------------------------------------------- um de cada vez
    # O unico com medida direta: a norma global do gradiente do modelo do mundo fica em
    # 384 (min 277, max 649) no tamanho de lote do contrato, contra um limite de 100.
    # 100% dos passos batem, cada um escalado por ~0,26. A referencia usa 1000 aqui e
    # 100 no ator-critico (run_experiment.py:246-250). Ver docs/DREAMERV3.md 7.1.
    "clip1000":        {"max_grad_norm_modelo": 1000.0},

    # z de 16x16 para 32x32. Na referencia o latente e 32x32 em TODOS os tamanhos
    # regulares, de XXS a XL -- so `h`, a largura densa e a CNN escalam. dim_estado
    # sai de 512 para 1280, entao este braco custa mais que os outros tres somados.
    "latente32x32":    {"preset": "dreamer_small_32x32"},

    # LayerNorm nas convolucoes (era GroupNormalization) e o bloco pre-GRU
    # Dense -> LayerNorm -> SiLU (era Dense cru). Ver nets/dreamer.build_entrada_gru.
    "normas_do_paper": {"norma": "camada", "pre_gru_normalizado": True},

    # ---------------------------------------------------- os dois de orcamento
    # A curva de 64,37 subiu 10,3 pontos no ultimo milhao e nao dobrou. razao 32 e o
    # proximo degrau, e custa o do MuZero (~12 h por semente).
    "razao32":  {"train_ratio": 32.0},
    # 64 e o batch_length da referencia. Aqui METADE os passos de gradiente para a
    # mesma razao, que e o contrario do que a curva pede -- roda por fidelidade, nao
    # por expectativa.
    "janela64": {"seq_len": 64},
}
print(f"braco: {BRACO}  (o padrao e o 09_dreamerv3; aqui se ACRESCENTA fidelidade a ele)")
for _k, _v in sorted(BRACOS[BRACO].items()):
    print(f"   {_k} = {_v!r}")

"""


ABLACOES = {

    "alphazero": (BRACOS_ABLACAO, BRACO_PADRAO, _PRE_CFG_ABLACAO),
    "muzero": (BRACOS_MUZERO, BRACO_PADRAO_MUZERO, _PRE_CFG_MUZERO),
    "acktr": (BRACOS_ACKTR, BRACO_PADRAO_ACKTR, _PRE_CFG_ACKTR),
    "lbc": (BRACOS_LBC, BRACO_PADRAO_LBC, _PRE_CFG_LBC),
    "lbc_ouro": (BRACOS_OURO, BRACO_PADRAO_OURO, _PRE_CFG_OURO),
    "dreamer": (BRACOS_DREAMER, BRACO_PADRAO_DREAMER, _PRE_CFG_DREAMER),
}

#: Braços que a célula de diagnóstico curta **não** roda, por ablação. Só o ACKTR tem —
#: nos outros dois notebooks a célula curta não desliga nada do que os braços mexem.
ABLACOES_SO_TREINO = {
    "acktr": BRACOS_SO_TREINO_ACKTR,
}


NOTEBOOKS = [
    {
        "arquivo": "99_ablacoes.ipynb",
        "titulo": "Ablações — arquitetura e otimizador",
        "modulos": ["snakeai/memory/replay.py", "snakeai/agents/dqn.py"],
        "agente": "DQN",
        "config": "DQNConfig",
        "resumo": "Dois eixos que o repositório antigo nunca conseguiu medir: qual tronco "
                  "convolucional é melhor, e se o otimizador importa. O segundo é o "
                  "sucessor do K-FAC, que dependia de `tensorflow.contrib` e não roda "
                  "desde o TF2.",
    },
    {
        "arquivo": "01_ppo.ipynb",
        "titulo": "PPO",
        "modulos": ["snakeai/agents/ppo.py"],
        "agente": "PPO",
        "config": "PPOConfig",
        "resumo": "A referência do benchmark. Clipping, GAE(λ), early stop por KL.",
    },
    {
        "arquivo": "02_dqn.ipynb",
        "titulo": "DQN — a família inteira",
        "modulos": ["snakeai/memory/replay.py", "snakeai/agents/dqn.py"],
        "agente": "DQN",
        "config": "DQNConfig",
        "resumo": "double, dueling, PER, noisy, n-step e C51 como flags independentes. "
                  "Ligar todas é Rainbow; nenhuma é o DQN de 2013.",
    },
    {
        "arquivo": "03_rainbow.ipynb",
        "titulo": "Rainbow — os seis componentes juntos",
        "modulos": ["snakeai/memory/replay.py", "snakeai/agents/dqn.py",
                    "snakeai/agents/rainbow.py"],
        "agente": "Rainbow",
        "config": "RainbowConfig",
        "resumo": "double + dueling + PER + n-step + noisy + C51. Não é algoritmo novo — "
                  "é a soma canônica da família DQN, com linha própria na arena para não "
                  "virar um rótulo ilegível.",
    },
    {
        "arquivo": "04_a2c.ipynb",
        "titulo": "A2C — o controle experimental",
        "modulos": ["snakeai/agents/ppo.py", "snakeai/agents/a2c.py"],
        "agente": "A2C",
        "config": "A2CConfig",
        "resumo": "PPO sem clipping e sem reaproveitar o rollout. A diferença entre as "
                  "duas curvas mede exatamente quanto essas duas coisas valem.",
    },
    {
        "arquivo": "05_acer.ipynb",
        "titulo": "ACER",
        "modulos": ["snakeai/memory/trajectory.py", "snakeai/agents/acer.py"],
        "agente": "ACER",
        "config": "ACERConfig",
        "resumo": "Retrace(λ), IS truncado com correção de viés, região de confiança.",
    },
    {
        "arquivo": "06_alphazero.ipynb",
        "celulas_extra": [{"md": ENSAIO_MD, "codigo": ENSAIO_CODE, "titulo": "Ensaio"}],
        "celulas_pos_veredito": [{"md": BUSCA_MD, "codigo": BUSCA_CODE,
                                  "titulo": "Veredito com busca"}],
        "titulo": "AlphaZero — busca sobre o simulador real",
        "modulos": ["snakeai/search/dinamica.py", "snakeai/search/mcts.py",
                    "snakeai/agents/alphazero.py"],
        "agente": "AlphaZero",
        "config": "AlphaZeroConfig",
        "resumo": "Snake é determinístico e o simulador é rápido — então a árvore percorre "
                  "o jogo de verdade, sem precisar aprender um modelo do mundo. Abra e rode: "
                  "os padrões são os da versão consertada.\n\n"
                  "**O que mudou, e por quê.** A primeira execução de 5 M passos terminou em "
                  "**10,62** com **86,9% dos episódios morrendo de fome** — o pior número da "
                  "arena. A autópsia achou três defeitos somados, todos medidos em separado "
                  "(§2.27–§2.29 da revisão): o PUCT dava `Q = 0` a um filho não visitado e, "
                  "com o valor positivo que este jogo produz, a busca passava a **confirmar** "
                  "a rede em vez de discordar dela; o alvo de valor não normalizado dominava "
                  "o tronco compartilhado numa razão de gradiente de 71×; e a mesma "
                  "distribuição temperada que escolhia a ação virava o alvo de treino, "
                  "levando a entropia do alvo de 0,66 a 0,015 — rótulo duro, o oposto de "
                  "destilar a distribuição de visitas.\n\n"
                  "Os onze consertos são o padrão desde então. A execução anterior virou o "
                  "braço `sem_correcoes` do `93_alphazero_ablacoes`, que mede quanto cada um "
                  "valeu removendo-os um a um. Ver "
                  "[`docs/BUSCA_DEGENERADA.md`]"
                  "(https://github.com/voaneves/snake-arena/blob/main/docs/BUSCA_DEGENERADA.md).\n\n"
                  "**Duas colunas, de propósito.** A curva oficial mede a rede pura, greedy, "
                  "sem busca — é o que torna as curvas comparáveis, já que a busca gasta 33 "
                  "avaliações de rede por jogada contra 1 do PPO. A célula *Veredito com "
                  "busca* mede o agente como você o levaria para jogar, no mesmo protocolo, "
                  "e grava em `meta[\"com_busca\"]`.",
    },
    {
        "arquivo": "07_muzero.ipynb",
        "celulas_pos_veredito": [{"md": BUSCA_MD, "codigo": BUSCA_CODE,
                                  "titulo": "Veredito com busca"}],
        "titulo": "MuZero — a mesma busca, sobre um modelo aprendido",
        "modulos": ["snakeai/search/dinamica.py", "snakeai/search/mcts.py",
                    "snakeai/nets/muzero.py", "snakeai/agents/muzero.py"],
        "agente": "MuZero",
        "config": "MuZeroConfig",
        "resumo": "Deve perder para o AlphaZero — o simulador aqui é exato e gratuito. "
                  "O que se mede é quanto custa não tê-lo, e a comparação é limpa porque o "
                  "algoritmo de busca é **o mesmo objeto**: muda só o que a árvore "
                  "percorre.\n\n"
                  "E é exatamente por ser o mesmo objeto que os três defeitos achados na "
                  "primeira execução do AlphaZero (§2.27–§2.29) estavam aqui também: o "
                  "PUCT dando `Q = 0` a filho não visitado — com o valor positivo que este "
                  "jogo produz, a busca só confirmava a rede em vez de discordar dela —, o "
                  "alvo de valor não normalizado dominando o tronco, e a temperatura "
                  "transformando o alvo de política em rótulo duro. Os consertos já são o "
                  "padrão aqui: ao contrário do AlphaZero, o MuZero nunca rodou sob o "
                  "contrato, então não havia execução de controle a preservar. Ver "
                  "[`docs/BUSCA_DEGENERADA.md`]"
                  "(https://github.com/voaneves/snake-arena/blob/main/docs/BUSCA_DEGENERADA.md).\n\n"
                  "**Duas colunas.** A curva oficial mede a política pura de `h`+`f`, sem "
                  "busca. A célula *Veredito com busca* mede o agente como ele de fato "
                  "joga, no mesmo protocolo, e grava em `meta[\"com_busca\"]`.",
    },
    {
        "arquivo": "08_acktr.ipynb",
        "titulo": "ACKTR — gradiente natural com K-FAC",
        "modulos": ["snakeai/kfac.py", "snakeai/agents/ppo.py", "snakeai/agents/a2c.py",
                    "snakeai/agents/acktr.py"],
        "agente": "ACKTR",
        "config": "ACKTRConfig",
        "resumo": "A dívida de 2019 paga: quatro notebooks do `colab-rl` tentaram K-FAC "
                  "via `tensorflow.contrib` e nenhum roda. Aqui a curvatura é aproximada "
                  "por fatores de Kronecker em Keras 3 puro, e o tamanho do passo sai de "
                  "uma KL alvo, não do learning rate. Compare com `04_a2c`: é o mesmo "
                  "algoritmo com uma única troca.\n\n"
                  "A região de confiança vem **calibrada** por padrão: sem isso `kl_max` "
                  "é um alvo nominal que a Fisher aproximada erra por ~7×, e a mesma "
                  "semente entregou 83,91 num Colab e 64,53 num Kaggle. Com a KL entregue "
                  "presa em ~0,007, o ACKTR fecha ~90% dos tabuleiros. A versão sem "
                  "calibrar é o braço `controle` do `98_acktr_ablacoes` (o antigo "
                  "`98_acktr_kl_nominal`, aposentado quando a ablação passou a cobrir "
                  "os dois eixos numa execução só).",
    },
    {
        "arquivo": "12_acektr.ipynb",
        "titulo": "ACEKTR — os autovalores medidos, não fatorados",
        "modulos": ["snakeai/kfac.py", "snakeai/agents/ppo.py", "snakeai/agents/a2c.py",
                    "snakeai/agents/acktr.py", "snakeai/agents/acektr.py"],
        "agente": "ACEKTR",
        "config": "ACEKTRConfig",
        "resumo": "O `08_acktr` com o EK-FAC no lugar do K-FAC — e, desde 01/09, no "
                  "**regime que o paper propõe**.\n\n"
                  "De `A ⊗ G = (U_A ⊗ U_G)(S_A ⊗ S_G)(U_A ⊗ U_G)ᵀ` o K-FAC tira duas "
                  "coisas, e só uma se justifica: uma **base** de autovetores (defensável) "
                  "e uma **escala por eixo** obrigada a ter forma de produto, "
                  "`λ_A(j)·λ_G(i)` (que não vem de lugar nenhum além de ter saído junto). "
                  "O EK-FAC fica com a base e **mede** as escalas. Teorema 2: `s*` é a "
                  "melhor escala diagonal naquela base. Teorema 3: nunca é pior que o "
                  "K-FAC.\n\n"
                  "**Leia isto antes de rodar.** A execução de 01/09 fechou em 71,07 "
                  "contra 89,78 do ACKTR, e a leitura óbvia — o EK-FAC é pior — está "
                  "errada. As duas execuções não estavam pareadas: o `A2CConfig.rollout` "
                  "foi de 16 para 5 no commit `7cdfe2c`, um dia **depois** das três "
                  "sementes gravadas do ACKTR, e o `ACKTRConfig` herdava esse campo. Até "
                  "1,5 M de passos o ACEKTR estava no topo da faixa das três sementes; ele "
                  "separou por baixo logo depois de o shaping decair a zero em 1,25 M, que "
                  "é onde `γλ^T` decide quanto do crédito passa pelo GAE — 76% no "
                  "bootstrap com T=5 contra 40% com T=16. E não faltou passo: o ACEKTR "
                  "acumulou `Σ√KL` de 202 contra 57–73 do ACKTR. Andou 3,6× mais, chegou "
                  "20 pontos abaixo.\n\n"
                  "**A segunda tentativa também não valeu, e por outro motivo.** Em "
                  "02/09 o `inv_every` foi a 50 — o regime de amortização do paper, base "
                  "rara e escalas sempre. Fechou em 74,47 com **0,4%** de tabuleiros "
                  "cheios: média maior que a de 01/09 e taxa de vitória 44× menor. O "
                  "`ekfac_desvio` foi a **69,6** dentro da janela contra 0,2–0,4 com "
                  "janela de 10, e o pico escala com o comprimento da janela — ou seja "
                  "ele mede **base velha**, não violação de Kronecker. Com 610 "
                  "atualizações no orçamento inteiro, 50 delas são 8% do treino: a "
                  "premissa do paper não vale neste regime.\n\n"
                  "**O que este notebook roda hoje**, e é o braço oficial `acektr/"
                  "resnet_small` com três sementes (74,30 · 80,02 · 82,01): `rollout=16` "
                  "restaurado no `ACKTRConfig`; `inv_every=10`, base fresca, porque o "
                  "conserto da queixa do §3.2 é **estimador melhor** e não janela maior; "
                  "`escalas_acumuladas=True`, a média acumulada dentro da janela da base, "
                  "que é o estimador de mínima variância onde não há deriva a esquecer; e "
                  "`kl_cal_debias=True` com `kl_fator_inicial=15`, porque a média móvel da "
                  "calibração tem constante de tempo de ~50 atualizações num orçamento de "
                  "610 e gastava 8% do treino com o alvo efetivo até 20× maior que o "
                  "pedido — tempo suficiente para a entropia cair de 1,06 para 0,29 e não "
                  "voltar.\n\n"
                  "**O padrão não ganha marca no nome.** Este notebook, sem tocar em "
                  "nada, grava `acektr/resnet_small`. Quem desvia é quem aparece: "
                  "`+s_ema` para a média móvel da implementação de referência, `+base50` "
                  "para o regime do paper, `+sem_correcao` para o controle que desliga a "
                  "medição e vira o K-FAC bit a bit. Ver `docs/EKFAC.md` §3.2, §3.3, §5.1 "
                  "e §5.2 — esta última é o par limpo, e a resposta que ele deu."},
    {
        "arquivo": "13_meme.ipynb",
        "titulo": "MEME — o Agent57 com sete consertos",
        "modulos": ["snakeai/bandit.py", "snakeai/memory/replay.py",
                    "snakeai/memory/sequencia.py", "snakeai/nets/meme.py",
                    "snakeai/agents/meme.py"],
        "agente": "MEME",
        "config": "MEMEConfig",
        "rede_padrao": "nfnet_small",
        "pre_cfg": PRE_CFG_MEME,
        "extra_cfg": ("    gamma_max=GAMMA_MAX,\n"
                      "    epsilon_acao=EPSILON_ACAO,\n"
                      "    replay_ratio=SPI,\n"),
        "resumo":
            "O paper se chama *Human-level Atari 200x faster*, e o \"200x\" é o assunto. O "
            "Agent57 foi o primeiro agente a passar do humano nos 57 jogos do ALE e cobrou "
            "**78 bilhões** de quadros por isso; o MEME faz o mesmo em **390 milhões**. Não "
            "é um algoritmo novo — é o Agent57 com sete consertos, cada um endereçando um "
            "gargalo nomeado, e o paper os rotula por tipo de limitação. Este notebook roda "
            "os sete.\n\n"
            "| | o gargalo | o conserto |\n"
            "|---|---|---|\n"
            "| **A1** | a rede-alvo é um teto de velocidade: nada aprendido propaga mais "
            "rápido do que ela é copiada | bootstrap pela rede **online**, estabilizado por "
            "uma região de confiança que mascara o passo só quando o valor saiu de `α·σ` "
            "**e** o erro de TD aponta para fora (eqs. 1 e 2) |\n"
            "| **A2** | o Retrace corta traços agressivamente sob política `ε`-gulosa; o "
            "Q(λ) do Peng não corrige nada | **Soft Watkins Q(λ)**: o corte do Watkins com "
            "tolerância `κ` e esperança sob `π` no lugar do `max` (eqs. 3 e 4) |\n"
            "| **B1** | 16 políticas com `γ` de 0,97 a 0,9997 produzem `Q` de escalas "
            "incomparáveis, e a maior domina o gradiente | erro de TD dividido por "
            "`σ_j = max(σ^corrente, σ^lote, 0,01)`, na perda **e** na prioridade |\n"
            "| **B2** | o Agent57 treina só a política que coletou a trajetória | treino de "
            "**mistura cruzada**: peso `η` na de comportamento, `(1−η)/N` no resto (eq. 5) |\n"
            "| **C1** | camadas de normalização atrapalharam no cenário deles | tronco "
            "NFNet, sem normalização, com profundidade estocástica de máscara **fixa ao "
            "longo da trajetória** |\n"
            "| **C2** | `Q_e` e `Q_i` em redes separadas custam caro e impedem compartilhar "
            "features | tronco compartilhado e perda sobre o `Q` **combinado** — a eq. 6 "
            "mostra que a perda decomposta perde os termos cruzados |\n"
            "| **D** | a ação gulosa troca a cada atualização (*policy churn*), e isso "
            "envenena as correções off-policy | cabeça `π_dist` **destilada** da política "
            "`ε`-gulosa induzida por `Q` (eq. 8). É ela quem age, e é sob ela que o Soft "
            "Watkins toma esperança |\n\n"
            "Mais o que o MEME herda do Agent57 e sem o que nada disso significa nada: a "
            "**família de 16 políticas** `(β_j, γ_j)` das eqs. 9 e 10, o **bandit UCB "
            "descontado** que escolhe qual delas age em cada episódio, e a recompensa "
            "intrínseca **NGU** — novidade episódica por k-vizinhos sobre um embedding "
            "controlável, modulada por RND de longo prazo.\n\n"
            "**A rede é a do Apêndice B, inteira.** Tronco NFNet sem camadas de "
            "normalização (`C1`), as seis features não-visuais do B.2 — ação anterior, as "
            "três recompensas anteriores e o *embedding* de predição de ação — projetadas "
            "em 192 e concatenadas com o tronco, um núcleo **LSTM**, e as cabeças sobre "
            "`concat(entrada do núcleo, saída da LSTM)`. O replay guarda o estado "
            "recorrente de cada passo, que é o que `Burn-in = 0` da Tabela 2 pressupõe: "
            "sem estado guardado o learner desenrolaria a janela a partir de uma memória "
            "vazia enquanto o ator a percorreu com a memória cheia.\n\n"
            "**O que você está vendo na arena.** A política medida é o membro `0` da "
            "família: `β_0 = 0`, a única treinada **só** na recompensa do jogo, com "
            "`γ = 0,9997`. As outras 15 existem para explorar e para dar gradiente às 16 "
            "cabeças de uma vez; nenhuma delas entra no número. E ela é medida **com** o "
            "NGU ligado, como os *evaluators* do Apêndice D: alimentar zeros nos canais de "
            "recompensa intrínseca mediria uma política que nenhum passo do treino "
            "produziu.\n\n"
            "**O tronco padrão aqui é `nfnet_small`, e não o do contrato.** É o `C1`, e "
            "desligá-lo apagaria um dos sete consertos; o precedente é o `09_dreamerv3`, "
            "que também roda o tronco dele. O par comparável com os outros doze é "
            "`REDE = \"resnet_small\"`, que ganha identidade própria na arena pelo nome da "
            "variante — os dois têm ~1,2 M de parâmetros, então a diferença entre eles é "
            "de **normalização**, não de capacidade.\n\n"
            "**O que olhar, e o que as três primeiras execuções já responderam.** Elas "
            "terminaram em 12,2–12,9 pontos com 88–99% dos episódios encerrados por fome, "
            "e a autópsia está em `docs/MEME.md` §8. O resumo: **não houve atrator** — a "
            "fome já estava em 97% no passo 56 k, com score 0,6, e *caiu* ao longo do "
            "treino. O teto é eficiência de rota: **35 a 44 passos por comida**, contra um "
            "ótimo de 5 a 7, e 12 comidas a 37 passos é exatamente onde o limite "
            "`starve_base + 2·comprimento` corta. Três leituras, nesta ordem:\n\n"
            "* **`passos_por_comida` e `passos_por_comida_p95`** — a variável causal, "
            "medida a partir desta versão. Se a média cair e o p95 não, a rota média "
            "melhorou e a morte continua sendo de cauda;\n"
            "* **`lambda_medio`** é a Figura 5: quanto do traço sobrevive ao corte. "
            "Retrace fica em ~0,25; o Soft Watkins com `κ = 0,01` deveria ficar perto de "
            "0,8. Nas três execuções terminou em 0,92 — quase nada é cortado, porque a "
            "política destilada é quase determinística;\n"
            "* **`confianca_frac`** é a fração que **entra** na perda, e terminou em "
            "0,995: a região de confiança do `A1` estava inerte. `kl_frac` fechou em 0,99, "
            "o mesmo para a restrição do `D`. Dois dos sete consertos desligados no fim do "
            "treino, e `alvo_periodo` é o botão do primeiro.\n\n"
            "**A suspeita principal é o `γ`.** A política medida é o membro 0, e as eqs. 9 "
            "e 10 amarram `β` e `γ` em direções opostas: o único braço puramente "
            "extrínseco é também o de horizonte mais longo, `γ = 0,9997` — 3.333 passos, "
            "num episódio de ~400. Comer daqui a 10 passos vale 0,9970 e daqui a 40 vale "
            "0,9880: **0,9% de diferença**. Com o `γ = 0,995` do SOAP a mesma comparação "
            "dá 13%, e o gradiente a favor de eficiência é ~14 vezes mais forte. O "
            "`GAMMA_MAX` da célula de parâmetros é esse botão, e mudá-lo marca a variante "
            "sozinho.\n\n"
            "**E o orçamento de gradiente.** O contrato dá 5 M passos de ambiente, e a "
            "`SPI` os converte em atualizações: com 6,0 são ~5.860, contra os ~2.900 das "
            "execuções de setembro (que rodaram a 3,0 por um erro de unidade, corrigido) e "
            "contra as ~38 mil do PPO no mesmo orçamento. O paper treina 250 M passos e "
            "compra ~293 mil. Subir a `SPI` custa computação, **não** passos de ambiente, "
            "que é o que o contrato iguala — a Figura 15 mede 10 como melhor em amostra e "
            "pior em tempo de parede. Os desvios declarados em relação ao paper estão em "
            "`docs/MEME.md` §7."},
    {
        "arquivo": "92_muzero_ablacoes.ipynb",
        "titulo": "MuZero — a oscila\u00e7\u00e3o e o peso do desenrolar",
        "modulos": ["snakeai/search/dinamica.py", "snakeai/search/mcts.py",
                    "snakeai/nets/muzero.py", "snakeai/agents/muzero.py"],
        "agente": "MuZero",
        "config": "MuZeroConfig",
        "param_braco": "muzero",
        "celulas_extra": [{"md": ENSAIO_MZ_MD, "codigo": ENSAIO_MZ_CODE,
                           "titulo": "Ensaio"}],
        "celulas_pos_veredito": [{"md": BUSCA_MD, "codigo": BUSCA_CODE,
                                  "titulo": "Veredito com busca"}],
        "resumo":
            "Este notebook **acrescenta** coisas ao padr\u00e3o, uma por vez — ao contr\u00e1rio do "
            "`93_alphazero_ablacoes`, que remove. A diferen\u00e7a n\u00e3o \u00e9 de estilo: l\u00e1 o padr\u00e3o "
            "\u00e9 a resposta e a pergunta \u00e9 quanto cada conserto valeu; aqui o padr\u00e3o \u00e9 o que "
            "produziu o problema.\n\n"
            "---\n\n"
            "### O que aconteceu em `muzero/unroll5/seed0`\n\n"
            "A execu\u00e7\u00e3o terminou em **49,26** com o melhor ponto em **66,05** (3,75 M) — "
            "16,8 pontos acima do final. \u00c9 tentador chamar isso de m\u00ednimo local. N\u00e3o \u00e9:\n\n"
            "| | 2,5 M | 3,0 M | 3,25 M | 3,75 M | 4,0 M | 5,0 M |\n"
            "|---|---|---|---|---|---|---|\n"
            "| **eval** (rede pura) | 60,44 | 33,25 | 31,74 | **66,05** | 48,05 | 49,26 |\n"
            "| **train** (a busca) | 58,30 | 60,34 | 60,16 | 59,79 | 59,34 | 58,02 |\n"
            "| `perda_pi` | 2,54 | 2,62 | 2,42 | 2,67 | 2,82 | **3,09** |\n\n"
            "O professor est\u00e1 est\u00e1vel. Quem oscila — entre 31,7 e 66,0, num protocolo de "
            "1000 epis\u00f3dios cujo erro padr\u00e3o \u00e9 de **0,9** — \u00e9 o aluno. E `perda_pi` **sobe** "
            "no \u00faltimo ter\u00e7o do or\u00e7amento **enquanto o `lr` desce**, o que descarta passo "
            "grande demais: n\u00e3o \u00e9 o otimizador passando do ponto, \u00e9 o alvo se afastando.\n\n"
            "O modo de falha dos pontos ruins tem assinatura: `fim_fome` \u00e9 **25,6%** no "
            "checkpoint final contra **5,8%** no melhor. A rede pura perde o impulso de ir "
            "atr\u00e1s da ma\u00e7\u00e3 no fim de jogo, e a busca resgata (`frac_fome` fica em ~0% no "
            "treino). Isso \u00e9 falha de **destila\u00e7\u00e3o**, n\u00e3o de busca.\n\n"
            "### A hip\u00f3tese principal, e por que `unroll=10` sozinho vai para o lado errado\n\n"
            "`perda_pi` \u00e9 uma **soma crua** sobre `K+1` termos: o passo 0, que sai de "
            "`f(h(o))` — a observa\u00e7\u00e3o **real**, o \u00fanico caminho que `politica()` usa na "
            "avalia\u00e7\u00e3o — e `K` passos imaginados, que saem de `f(g^k(...))`. Nenhum peso "
            "separa os dois. Medindo (`tools/diag_unroll.py`):\n\n"
            "| `unroll` | soma crua | com `normaliza_unroll` |\n"
            "|---|---|---|\n"
            "| 2 | 29,7% | 46,0% |\n"
            "| **5** (o padr\u00e3o) | **14,5%** | 46,0% |\n"
            "| **10** | **11,0%** | 55,2% |\n\n"
            "Ou seja: 85% do gradiente de pol\u00edtica treina um caminho que a m\u00e9trica oficial "
            "nunca percorre, e **aumentar o desenrolar dilui ainda mais o \u00fanico termo que "
            "produz o n\u00famero do contrato**. O paper n\u00e3o faz isso. O Ap\u00eandice G lista "
            "**duas** escalas de gradiente, textualmente: *\"we scale the loss of each "
            "head by 1/K\"* e *\"we scale the gradient at the start of the dynamics "
            "function by 1/2\"*. O reposit\u00f3rio tinha a segunda e n\u00e3o a primeira.\n\n"
            "Vale notar que a leitura literal da prosa \u2014 escalar os `K+1` termos, "
            "passo 0 inclu\u00eddo \u2014 n\u00e3o mudaria nada aqui: sob Adam, dividir a perda "
            "inteira por uma constante \u00e9 quase um no-op, porque o segundo momento "
            "normaliza; sobraria s\u00f3 um `clipnorm` mordendo menos. O que muda a "
            "**fatia** do passo 0 \u00e9 deix\u00e1-lo fora da escala, que \u00e9 o que o "
            "pseudoc\u00f3digo publicado faz e o que `normaliza_unroll` implementa. "
            "Ver \u00a72.31.\n\n"
            "### Como rodar, em ordem de prioridade\n\n"
            "Cada bra\u00e7o custa ~7 h. Escolha o `BRACO`, rode o ensaio (2 min — ele confere "
            "que `frac_pi_0` saiu no valor esperado, que \u00e9 o jeito de pegar uma chave que "
            "n\u00e3o chegou no `cfg`) e depois o treino. Compare com `07_muzero` **na mesma "
            "semente**; o `sufixo_variante` mantém os bra\u00e7os separados na arena.\n\n"
            "0. **`apendice_h_f`** \u2014 **o bra\u00e7o pr\u00e9-selecionado, e ele existe por causa "
            "da aut\u00f3psia do `apendice_h`.** Aquele bra\u00e7o rodou (`unroll5_apendice_h/seed0`) "
            "e o resultado tem duas metades opostas.\n\n"
            "**Consertou a destila\u00e7\u00e3o, e por larga margem.** A rede pura foi de 49,26 para "
            "**69,73**, `perda_pi` caiu de 3,09 para **0,56**, `perda_v` de 0,194 para 0,046, e o "
            "`melhor` passou a ser o `last` \u2014 a oscila\u00e7\u00e3o de 33 a 66 que motivou este "
            "notebook **desapareceu**. A hip\u00f3tese do \u00a72.31 estava certa e est\u00e1 fechada.\n\n"
            "**E n\u00e3o ligou a busca.** Com busca: **68,09**. Sem: **69,73**. Como `g` agora "
            "viaja no checkpoint, deu para abrir a \u00e1rvore de uma execu\u00e7\u00e3o real pela primeira "
            "vez, e o diagn\u00f3stico n\u00e3o \u00e9 or\u00e7amento de busca:\n\n"
            "| medida | valor |\n|---|---:|\n"
            "| a busca troca a a\u00e7\u00e3o do prior em | **0,73%** dos lances |\n"
            "| KL entre a pol\u00edtica de visitas e o prior | **0,015** nats |\n"
            "| ramifica\u00e7\u00e3o m\u00e9dia da \u00e1rvore (de 3 poss\u00edveis) | **1,42** |\n"
            "| profundidade da varia\u00e7\u00e3o principal, 24 sims | **11,0** plies |\n"
            "| o mesmo, com `c_puct` de 1,5 a **12** | **n\u00e3o muda nada** |\n\n"
            "A \u00e1rvore \u00e9 uma **corrente**, n\u00e3o uma \u00e1rvore: gasta as 24 simula\u00e7\u00f5es descendo "
            "11 plies numa linha s\u00f3 \u2014 o dobro do `unroll = 5` em que `g` foi treinado. E "
            "`c_puct` \u00e9 inerte porque ele multiplica **todos** os termos de explora\u00e7\u00e3o "
            "igualmente; quando o Q n\u00e3o carrega informa\u00e7\u00e3o, o PUCT degenera em amostrar o "
            "prior, e a\u00ed n\u00e3o h\u00e1 constante que salve.\n\n"
            "**Por que o Q n\u00e3o carrega informa\u00e7\u00e3o**, medido no mesmo checkpoint:\n\n"
            "| | letal | segura | margem |\n|---|---:|---:|---:|\n"
            "| Q **real** (do simulador) | \u22121,00 | 13,38 | **14,38** |\n"
            "| Q que o modelo **imagina** | 13,13 | 13,24 | **0,11** |\n\n"
            "Compress\u00e3o de **127\u00d7**, e correla\u00e7\u00e3o de **0,084** entre os dois. Seguir o "
            "argmax desse Q, sem \u00e1rvore nenhuma, morre **31\u00d7 mais** que seguir o prior "
            "(uma morte a cada 183 passos contra uma a cada 5.760). A busca n\u00e3o est\u00e1 "
            "desligada: ela est\u00e1 **corretamente ignorando** um Q que \u00e9 ru\u00eddo.\n\n"
            "**E a culpa n\u00e3o \u00e9 da din\u00e2mica.** `g` separa as tr\u00eas a\u00e7\u00f5es no latente melhor "
            "que a pr\u00f3pria realidade (dist\u00e2ncia 11,64 contra 7,58 dos estados reais). A "
            "informa\u00e7\u00e3o est\u00e1 l\u00e1 \u2014 quem n\u00e3o consegue l\u00ea-la \u00e9 a **cabe\u00e7a escalar**. Uma "
            "cabe\u00e7a treinada com erro quadr\u00e1tico **regride para a m\u00e9dia** de um alvo "
            "bimodal e raro: a\u00e7\u00f5es letais s\u00e3o 5,7% das transi\u00e7\u00f5es, a m\u00e9dia condicional \u00e9 "
            "12,6, e o modelo prev\u00ea 13,13 para a letal. Ele n\u00e3o est\u00e1 errando: est\u00e1 "
            "acertando a m\u00e9dia, que \u00e9 exatamente o que o MSE pede.\n\n"
            "\u00c9 isto que o **Ap\u00eandice F** conserta, e o paper nunca fez regress\u00e3o escalar: "
            "entropia cruzada sobre um suporte discreto p\u00f5e massa em \u22121 **e** em +13 ao "
            "mesmo tempo. O dimensionamento importa e o `categorico` antigo n\u00e3o servia: 121 "
            "\u00e1tomos com `symlog` d\u00e3o **1,02** de resolu\u00e7\u00e3o real perto de V = 13,4, mais "
            "grosso que o sinal. O paper usa 601 \u00e1tomos em [\u2212300, 300] com `h`, "
            "espa\u00e7amento 0,0555; com `teto_suporte = 60`, **249 \u00e1tomos em `h` d\u00e3o "
            "0,05541** \u2014 o espa\u00e7amento do paper \u2014 e 0,42 de resolu\u00e7\u00e3o real. `hf_symlog` e "
            "`hf_121` atribuem a transforma\u00e7\u00e3o e o dimensionamento.\n\n"
            "E fecha a hist\u00f3ria da quimera: `coef_valor = 0,25` \u00e9 o peso que o Ap\u00eandice H "
            "d\u00e1 a uma cabe\u00e7a de **entropia cruzada**. Aplic\u00e1-lo a uma cabe\u00e7a de erro "
            "quadr\u00e1tico, cuja perda vive em 0,05 em vez de ~5, era mais uma coluna trocada.\n\n"
            "**O teto que nem isso remove.** Mesmo com a recompensa perfeita, o Q imaginado "
            "de uma a\u00e7\u00e3o letal seria `\u22121 + \u03b3\u00b7V \u2248 12,4` contra 13,4 da segura: margem **1,0** "
            "contra as **14,4** reais. Os outros 13,4 vêm de o epis\u00f3dio **acabar**, e a "
            "`DinamicaAprendida` n\u00e3o prev\u00ea termina\u00e7\u00e3o \u2014 \u00e9 o MuZero do paper. Ent\u00e3o o "
            "Ap\u00eandice F sobe a margem de 0,11 para ~1,0 (9\u00d7) e para a\u00ed. Ver a se\u00e7\u00e3o final "
            "do `docs/BUSCA_DEGENERADA.md`.\n"
            "0b. **`apendice_h_f_cont`** \u2014 o mesmo, **mais a cabe\u00e7a de termina\u00e7\u00e3o**, "
            "e este \u00e9 o \u00fanico bra\u00e7o do notebook que **n\u00e3o \u00e9 o MuZero do paper** \u2014 leva "
            "marca `+cont` na variante por isso. Ele vai atr\u00e1s dos 14\u00d7 que o Ap\u00eandice F "
            "n\u00e3o fecha: dos 14,38 de margem real entre morrer e sobreviver, **13,38 v\u00eam de "
            "o epis\u00f3dio acabar**, n\u00e3o da recompensa de \u22121.\n"
            "   O `MCTS` n\u00e3o muda uma linha \u2014 ele j\u00e1 para num n\u00f3 terminal e zera o valor "
            "dele no backup; faltava quem dissesse `done`. E a cabe\u00e7a **sozinha n\u00e3o "
            "conserta nada**: com 0,063% de mortes na fita, a entropia cruzada colapsa em "
            "\"sempre continua\" (P(fim) 0,0073 na a\u00e7\u00e3o letal contra 0,0069 na segura, ordem "
            "certa em 34,5%). O que a faz funcionar \u00e9 a **m\u00e1scara**, que o ambiente j\u00e1 "
            "entrega de gra\u00e7a: supervisionando as tr\u00eas a\u00e7\u00f5es da raiz contra ela, a cobertura "
            "vai aos 11,57% que a \u00e1rvore pergunta e a ordem certa vai a **100%**. `cont` e "
            "`cont_sem_mascara` s\u00e3o o par que atribui isso, e a previs\u00e3o pr\u00e9-registrada \u00e9 "
            "que o segundo fique inerte.\n"
            "1. **`apendice_h`** \u2014 **a raz\u00e3o \u00e9 que o "
            "config de hoje n\u00e3o \u00e9 o de nenhuma das duas variantes publicadas.** O paper "
            "descreve o MuZero puro (Ap\u00eandice G) e o MuZero Reanalyse (Ap\u00eandice H), e "
            "o `07_muzero` pega uma coluna de cada: as **2,0 amostras por estado** e o "
            "`coef_valor = 0,25` s\u00e3o do Reanalyse; o `n_step = 10`, o sorteio uniforme e "
            "a aus\u00eancia de rede alvo s\u00e3o do MuZero puro. O Ap\u00eandice H \u00e9 expl\u00edcito em "
            "que os n\u00fameros andam juntos \u2014 o re\u00faso subiu de 0,1 para 2,0 **e** "
            "*\"several other hyperparameters were adjusted \u2014 primarily to increase "
            "sample reuse and avoid overfitting of the value function\"*. Re\u00faso alto sem "
            "alvo fresco \u00e9 a metade cara do Reanalyse sem a metade que a justifica: cada "
            "amostra \u00e9 treinada 20\u00d7 mais que no MuZero puro, contra um alvo de visitas "
            "produzido por uma rede `g` de dezenas de itera\u00e7\u00f5es atr\u00e1s. Este bra\u00e7o "
            "fecha a coluna: `n_step = 5`, `per = 1`, `reanalise = 0,80`, "
            "`rede_alvo = 25` e `normaliza_unroll`.\n"
            "   Os cinco `h_sem_*` s\u00e3o ele **menos uma pe\u00e7a de cada vez** \u2014 sem eles o "
            "`apendice_h` muda cinco coisas ao mesmo tempo e n\u00e3o atribui nada. Rode-os "
            "depois, e s\u00f3 se o `apendice_h` ganhar do controle.\n"
            "2. **`normaliza_unroll`** \u2014 a hip\u00f3tese barata, e a que isola **uma** "
            "coisa que o Ap\u00eandice G manda fazer e o reposit\u00f3rio n\u00e3o fazia. \u00c9 de gra\u00e7a: "
            "mesmo custo por atualiza\u00e7\u00e3o. Se voc\u00ea quer uma execu\u00e7\u00e3o s\u00f3 e ela precisa "
            "atribuir em vez de vencer, \u00e9 esta \u2014 e ela tamb\u00e9m j\u00e1 rodou: "
            "`muzero/unroll5_normaliza_unroll/seed0` fechou em 42,70, abaixo do "
            "controle, com a busca em 60,45 contra 58,02. Uma semente n\u00e3o decide, mas "
            "\u00e9 a evid\u00eancia de que o peso sozinho n\u00e3o fecha o v\u00e3o.\n"
            "3. **`apendice_g`** \u2014 a outra sa\u00edda, e a barata: em vez de sustentar o "
            "re\u00faso com alvo fresco, **sair dele**. `epochs_por_iter = 1` d\u00e1 0,125 "
            "amostras por estado, que \u00e9 o 0,1 do MuZero puro, e a\u00ed alvo velho deixa de "
            "ser problema porque cada amostra \u00e9 vista uma vez. Custa or\u00e7amento de "
            "gradiente (\u00a72.1), e a previs\u00e3o pr\u00e9-registrada \u00e9 que ele **perde** para o "
            "`apendice_h`: 4.900 atualiza\u00e7\u00f5es j\u00e1 foram medidas como pouco aqui.\n"
            "4. **`reuso_do_paper`** ou os **`reanalise_*`** \u2014 8 \u00e9pocas \u00d7 256 sobre 1.024 "
            "passos novos d\u00e3o **2,0 amostras por estado**. O paper usa 0,1 no MuZero puro "
            "e sobe para 2,0 s\u00f3 no **Reanalyse** (Ap\u00eandice H) \u2014 que refaz a busca com a "
            "rede atual em 80% das atualiza\u00e7\u00f5es e usa rede alvo para o bootstrap. "
            "Estamos no re\u00faso do Reanalyse **sem** o Reanalyse (§2.32). Duas sa\u00eddas: "
            "`reuso_do_paper` volta ao re\u00faso do MuZero puro, de gra\u00e7a, pagando em "
            "or\u00e7amento de gradiente; os `reanalise_*` ficam com o re\u00faso alto e trazem o "
            "alvo fresco, pagando em busca \u2014 **1,32\u00d7 a 1,57\u00d7** de tempo de parede, "
            "medido em `tools/diag_reanalise.py`.\n"
            "   O custo \u00e9 **sublinear na fra\u00e7\u00e3o**, e isso decide qual rodar: as buscas "
            "s\u00e3o em lote, ent\u00e3o o n\u00famero de la\u00e7os de \u00e1rvore em Python \u00e9 `epochs_por_iter` "
            "qualquer que seja a fra\u00e7\u00e3o \u2014 s\u00f3 a largura do lote cresce. Numa **GPU**, "
            "onde o la\u00e7o domina e a largura \u00e9 quase de gra\u00e7a, `reanalise_80` custa quase "
            "o mesmo que `reanalise_25`: v\u00e1 direto ao n\u00famero do paper. `reanalise_sims` \u00e9 "
            "o bot\u00e3o de custo l\u00e1, e \u00e9 desvio do paper.\n"
            "5. **`unroll10_normalizado`** \u2014 o desenrolar longo sem diluir o passo 0.\n\n"
            "**`coef_valor_1` caiu de prioridade, e a corre\u00e7\u00e3o \u00e9 minha.** Eu o propus "
            "argumentando que `perda_v \u2248 0,19` em `symlog` vira uma banda de "
            "`[6,7; 17,5]` na escala real, e que valor ruidoso produz alvo de visitas "
            "ruidoso. O Ap\u00eandice H diz o contr\u00e1rio: o paper baixa o alvo de valor "
            "**para 0,25** contra 1,0 de pol\u00edtica e recompensa, e diz por qu\u00ea \u2014 "
            "*\"avoid overfitting of the value function\"*. Ou seja, 0,25 j\u00e1 \u00e9 o valor "
            "do paper, e subir para 1,0 \u00e9 ir contra ele. O bra\u00e7o continua porque a "
            "hip\u00f3tese \u00e9 test\u00e1vel; deixou de ser a segunda coisa a rodar.\n\n"
            "Os bra\u00e7os `unroll10` e `sims32` t\u00eam **previs\u00e3o pr\u00e9-registrada de n\u00e3o "
            "ajudar** (est\u00e3o no dicion\u00e1rio com a previs\u00e3o escrita ao lado). Rode-os se "
            "quiser o registro da falsifica\u00e7\u00e3o; n\u00e3o os rode esperando ganho.\n\n"
            "**A curva oficial mede a rede pura**, greedy, sem busca. Olhe o `[eval]`, n\u00e3o "
            "o `score` do log de treino, que \u00e9 o da busca — a diferen\u00e7a entre os dois \u00e9 "
            "exatamente o v\u00e3o que este notebook tenta fechar.",
    },
    {
        "arquivo": "93_alphazero_ablacoes.ipynb",
        "titulo": "AlphaZero — quanto cada conserto valeu",
        "modulos": ["snakeai/search/dinamica.py", "snakeai/search/mcts.py",
                    "snakeai/agents/alphazero.py"],
        "agente": "AlphaZero",
        "config": "AlphaZeroConfig",
        "param_braco": "alphazero",
        "celulas_extra": [{"md": ENSAIO_MD, "codigo": ENSAIO_CODE, "titulo": "Ensaio"}],
        "celulas_pos_veredito": [{"md": BUSCA_MD, "codigo": BUSCA_CODE,
                                  "titulo": "Veredito com busca"}],
        "resumo":
            "Este notebook **remove** coisas do padrão, uma por vez. Não é aqui que se roda "
            "o AlphaZero — o agente oficial é o `06_alphazero`, e o padrão dele já é a "
            "versão consertada. É a mesma inversão que o ACKTR sem calibrar sofreu quando "
            "a calibração da região de confiança venceu a medição e virou o padrão do `08`: "
            "o braço que sobrevive é o *sem*.\n\n"
            "**Como rodar.** Escolha o `BRACO`, rode o ensaio (2 min, pega o que é "
            "catastrófico antes de você gastar ~8 h) e depois o treino. Compare com "
            "`06_alphazero` **na mesma semente**; o `sufixo_variante` mantém os braços "
            "separados na arena. E olhe o `[eval]`, que mede a rede pura — não o `score` do "
            "log de treino, que é o da busca.\n\n"
            "---\n\n"
            "### De onde vieram os consertos\n\n"
            "A primeira execução de 5 M passos terminou com a política pura em **10,62** "
            "(pico 13,03 em 3,0 M), **86,9% dos episódios por fome** e 0% de tabuleiro "
            "cheio — o pior número da arena, com folga. Ela está aqui como o braço "
            "`sem_correcoes` e na arena como `alphazero/sims32_sem_correcoes/seed0`. A "
            "autópsia achou três defeitos somados, cada um medido em separado:\n\n"
            "| § | o defeito | a evidência |\n"
            "|---|---|---|\n"
            "| **2.27** | o PUCT dá `Q = 0` a um filho não visitado — a convenção do "
            "AlphaZero, correta onde o valor é uma `tanh` em `[-1,1]`. Aqui a cabeça é "
            "linear e o `valor_raiz` medido vai de 0,26 a **3,5**, então o bônus "
            "`c_puct·P·√N` só cobre a diferença onde o prior já é alto: a busca passa a "
            "**confirmar** a rede em vez de discordar dela | somar uma constante ao valor "
            "da folha — sem mudar o ranking de estado nenhum — leva o score de 21,70 (100% "
            "colisão) a **0,00** (100% fome) |\n"
            "| **2.28** | o alvo de valor não é normalizado e domina o tronco "
            "compartilhado | na execução real, `perda_v/perda_pi` = **57,6×** depois de "
            "4 M — a `perda_pi` desabou para 0,016 enquanto a `perda_v` **subiu** de 0,34 "
            "para 1,0 e nunca convergiu. No `|z|` real, `symlog` leva o gradiente de 71× "
            "para 14×, e `vf_coef=0,5` para 7,0× |\n"
            "| **2.29** | a mesma π temperada escolhe a ação **e** vira o alvo de treino; "
            "com τ = 0,25 as visitas são elevadas à quarta potência | entropia do alvo de "
            "0,66 para **0,015** nas contagens de visita reais — da metade do treino em "
            "diante a rede aprende rótulo duro, que é o oposto de destilar a distribuição "
            "de visitas |\n\n"
            "Mais dois botões menores que entraram junto: o orçamento de gradiente "
            "(~4.900 atualizações contra as ~38.300 do PPO) e o decaimento de `lr` — este "
            "era o único agente do repositório sem, e a execução antiga oscilava entre 9,6 "
            "e 12,5 nos últimos 2 M, com o `best` 2,4 pontos acima do `last`.\n\n"
            "### Os braços\n\n"
            "Três deles removem um **mecanismo inteiro** e respondem a pergunta em três "
            "execuções em vez de onze — é por onde começar:\n\n"
            "* `sem_conserto_da_busca` — desliga `fpu` e `q_normalizado` (§2.27)\n"
            "* `sem_conserto_do_tronco` — desliga `valor_symlog` e volta `vf_coef=1` (§2.28)\n"
            "* `sem_conserto_do_alvo` — desliga `temp_alvo` e `temp_passos` (§2.29)\n"
            "* `sem_correcoes` — desliga tudo; é o agente de 10,62\n\n"
            "Os outros isolam botão a botão dentro de cada mecanismo. E há dois que a "
            "literatura sugere e que **não** entraram no padrão: `busca64` (dobra o tempo "
            "de parede e a medição diz que compra ~1,3 plies de profundidade, não "
            "horizonte) e `gamma_995` (alinhamento com o resto do repositório, não "
            "conserto).\n\n"
            "Tudo em [`docs/BUSCA_DEGENERADA.md`]"
            "(https://github.com/voaneves/snake-arena/blob/main/docs/BUSCA_DEGENERADA.md), "
            "com os scripts que regeneram as tabelas (`tools/diag_busca.py`, "
            "`tools/diag_balanco_perdas.py`).",
    },
    {
        "arquivo": "94_rainbow_nstep3.ipynb",
        "titulo": "Rainbow com a janela de 3 do paper — o braço que não sai do chão",
        "modulos": ["snakeai/memory/replay.py", "snakeai/agents/dqn.py",
                    "snakeai/agents/rainbow.py"],
        "agente": "Rainbow",
        "config": "RainbowConfig",
        "extra_cfg": "    n_steps=3,",
        "resumo": "O braço de controle do `n_steps`, e o resultado mais violento do "
                  "repositório: **0,57 contra 65,43**, com uma única linha de diferença.\n\n"
                  "`n_steps=3` é o valor canônico do Rainbow (Hessel et al.) e era o padrão "
                  "aqui. Ele produziu uma execução que passou 5 M de passos no chão — e o "
                  "score sozinho diria \"não aprendeu\", o que é **falso**. A repartição "
                  "das causas de fim diz o que de fato aconteceu: **100% dos episódios "
                  "terminaram por fome e nenhum por colisão**. O agente aprendeu a "
                  "sobreviver e não a comer; num tabuleiro com máscara de ação, andar em "
                  "círculo é o ponto fixo mais barato que existe.\n\n"
                  "Com `n_steps=20` a mesma configuração faz 65,43, terminando 87,8% por "
                  "colisão — um agente que arrisca, com a decolagem saindo de ~1,85 M "
                  "passos para ~700 k.\n\n"
                  "O mecanismo é o alcance do sinal: o agente gasta ~12 passos por maçã, e "
                  "com uma janela de 3 a decisão que o levou até a comida sai do retorno "
                  "antes de a recompensa entrar — a atribuição de crédito passa a depender "
                  "só do bootstrap, que depende das sincronias do alvo. Com 20 a maçã entra "
                  "na mesma janela da decisão, e `γ**20 = 0,905` ainda reduz o peso do "
                  "bootstrap. O valor vem do **Data-Efficient Rainbow** (van Hasselt et "
                  "al., 2019), a configuração do Rainbow para o regime de poucos dados — "
                  "que é o regime de 5 M passos deste contrato.\n\n"
                  "Compare com `03_rainbow` na mesma semente. **Uma semente de cada lado** "
                  "— o tamanho do efeito não está estabelecido, a diferença qualitativa "
                  "está. Ver `docs/REVISAO_ALGORITMOS.md` §2.25.",
    },
    {
        "arquivo": "98_acktr_ablacoes.ipynb",
        "titulo": "ACKTR — de onde vem o estouro da região de confiança",
        "modulos": ["snakeai/kfac.py", "snakeai/agents/ppo.py", "snakeai/agents/a2c.py",
                    "snakeai/agents/acktr.py"],
        "agente": "ACKTR",
        "config": "ACKTRConfig",
        "param_braco": "acktr",
        "celulas_extra": [
            {"md": VARREDURA_MD, "codigo": VARREDURA_CODE,
             "titulo": "Varredura de kl_max"},
            {"md": DIAG_KL_MD, "codigo": DIAG_KL_CODE,
             "titulo": "Braços (secundário)"},
        ],
        "resumo":
            "**Se você veio rodar uma vez e ir embora: o braço padrão já é o certo.** "
"O dropdown abre em `definitiva`, que é a união do que tem medição — o "
"`rollout = 16` restaurado e a calibração da região de confiança debiasada com "
"prior 15. Aperte *Executar tudo* e ignore o "
"resto desta página. A lista do que ficou **de fora** desse braço, e por quê, "
"está no comentário dele na célula de parâmetros — ela é metade do valor do "
"braço, porque três coisas terem medição e as outras não é o resultado.\n\n"
            "---\n\n"
            "O resto do notebook é a investigação que produziu esses três itens.\n\n"
            "**A medição principal é a célula *Varredura de `kl_max`*, e ela não usa "
            "braço nenhum.** A pergunta certa não é *qual braço reduz a razão* — "
            "isso é uma comparação de sete vias, de uma estatística de cauda pesada, com "
            "mediadores que agem em silêncio. É **se a KL entregue responde à KL "
            "pedida**, e isso se mede num agente só, varrendo `kl_max` por duas décadas: "
            "inclinação ~1 em log–log significa que a região de confiança funciona, ~0 "
            "significa que existe um **piso** e `kl_max` é decorativo acima dele.\n\n"
            "Os braços vêm depois, como secundários, e a curva oficial (o treino de 5 M) "
            "só depois deles.\n\n"
            "---\n\n"
            "### O problema\n\n"
            "`escala_kl` devolve `η = √(2·kl_max / Δᵀ∇)`: o passo tal que **uma** "
            "atualização `ηΔ` induz `kl_max`. A KL medida sai de **4,4× a 12,4×** disso "
            "(quintis de uma execução de 5 M). A revisão atribui a diferença à Fisher "
            "aproximada subestimar a curvatura — e **essa atribuição é a premissa do "
            "ACEKTR**, que existe para corrigi-la com autovalores exatos.\n\n"
            "Há dois outros suspeitos no mesmo lugar, e nenhum é a Fisher:\n\n"
            "1. **O momento.** `η` é atribuído como `learning_rate` de um "
            "`SGD(momentum=0.9, nesterov=True)`. Com momento, o deslocamento em regime é "
            "até `ηΔ/(1−μ) = 10·ηΔ`, e a KL vai com o **quadrado** do passo. Os "
            "4,4×–12,4× medidos correspondem a uma amplificação de 2,1×–3,5× — "
            "exatamente o que um momento de 0,9 sobre gradientes parcialmente "
            "correlacionados produz. O `baselines` original escreve "
            "`MomentumOptimizer(lr·(1−momentum), momentum)`, e o fator `(1−μ)` está lá "
            "justamente para cancelar isto.\n"
            "2. **O `clipnorm`.** O `max_grad_norm = 0,5` herdado do PPO é aplicado pelo "
            "Keras **por variável, dentro do `apply_gradients`** — sobre a direção já "
            "pré-condicionada. No `baselines` o clip só existe no caminho SGD *cold* e "
            "nunca toca a direção natural. Direções naturais com `damping = 1e-2` têm "
            "norma bem maior que as cruas, então o clip provavelmente age quase sempre: "
            "distorce a razão entre camadas que é a razão de ser do K-FAC.\n\n"
            "### O que decide entre eles\n\n"
            "O padrão temporal **não** decide: a revisão nota que o estouro é maior no "
            "começo e usa isso a favor da Fisher (\"o erro encolhe conforme a média "
            "móvel dos fatores amadurece\"), mas gradientes sucessivos também são muito "
            "mais correlacionados no começo do treino, quando a política se move numa "
            "direção só. Os dois mecanismos preveem a mesma curva. **Só a intervenção "
            "separa.**\n\n"
            "`kl_calibrado = False` em **todos** os braços, e isso não é detalhe: ligado, "
            "ele mede a razão e pede `kl_max/c`, de modo que a KL entregue converge para "
            "o alvo *qualquer que seja a causa*. Medir com ele ligado responderia sempre "
            "\"está calibrado\".\n\n"
            "### Como ler o resultado\n\n"
            "| se a razão `KL/alvo` cair para ~1 em… | a causa é… |\n"
            "|---|---|\n"
            "| `sem_momento` | o momento — mas este braço joga fora a redução de variância |\n"
            "| `momento_descontado` | o momento, e **este é o conserto certo** (o do `baselines`) |\n"
            "| `sem_clip` | o `clipnorm` sobre a direção natural |\n"
            "| `sem_momento_sem_clip` | os dois juntos |\n"
            "| **nenhum** | a Fisher aproximada — a §2 sobrevive e o ACEKTR mantém a premissa |\n\n"
            "O braço padrão é `momento_descontado` porque é o único que, se estiver "
            "certo, é também o conserto que se quer manter. Três sementes oficiais do "
            "ACKTR estão gravadas: **nada aqui vira padrão sem medição.**",
    },
    {
        "arquivo": "96_ppo_orcamento_esparso.ipynb",
        "titulo": "PPO com o orçamento de gradiente antigo — o braço de controle",
        "modulos": ["snakeai/agents/ppo.py"],
        "agente": "PPO",
        "config": "PPOConfig.esparso",
        "resumo": "O mesmo orçamento de **ambiente** do contrato, gasto em ~2.400 "
                  "atualizações de gradiente em vez de ~38.300: `rollout` 96, três "
                  "épocas, oito minilotes de 6.144. Era o padrão até a ablação de "
                  "orçamento, e é o braço de controle dela. Três sementes de cada lado "
                  "deram 62,19 contra 80,90 de score e 4,4% contra 60,1% de tabuleiro "
                  "cheio — com a dispersão entre sementes caindo de 9,79 para 1,80. "
                  "Compare com `01_ppo` na mesma semente: a rede, o ambiente e o "
                  "orçamento de passos são idênticos. Ver `docs/ORCAMENTO_DE_GRADIENTE.md`.",
    },
    {
        "arquivo": "95_a2c_orcamento_esparso.ipynb",
        "titulo": "A2C com o rollout antigo \u2014 o mesmo eixo, numa terceira fam\u00edlia",
        "modulos": ["snakeai/agents/ppo.py", "snakeai/agents/a2c.py"],
        "agente": "A2C",
        "config": "A2CConfig.esparso",
        "resumo": "O bra\u00e7o de controle do or\u00e7amento de gradiente fora do PPO. O "
                  "`rollout` volta de 5 para 16, e os mesmos 5 milh\u00f5es de passos de "
                  "ambiente passam a ser gastos em ~610 atualiza\u00e7\u00f5es de lote 8.192 "
                  "em vez de ~1.953 de lote 2.560. \u00c9 o \u00fanico bot\u00e3o: o A2C n\u00e3o tem "
                  "\u00e9pocas nem minilotes para reaproveitar o rollout, ent\u00e3o aqui a "
                  "vari\u00e1vel aparece isolada de qualquer outra coisa \u2014 no PPO, `96` "
                  "mexe em tr\u00eas bot\u00f5es de uma vez. Compare com `04_a2c` na mesma "
                  "semente. Ver `docs/ORCAMENTO_DE_GRADIENTE.md`.",
    },
    {
        "arquivo": "97_ppo_canal_de_fome.ipynb",
        "titulo": "PPO com o sexto canal — quanto custa não ver o relógio da fome",
        "modulos": ["snakeai/agents/ppo.py"],
        "agente": "PPO",
        "config": "PPOConfig",
        "extra_cfg": ("    canal_fome=True,\n"
                      "    comparable=False,\n"
                      '    caveat="observação com 6 canais (fome), fora do contrato de 5",'),
        "resumo": "A observação do contrato tem 5 canais e **nenhum deles é a fome**, "
                  "enquanto o limite é `100 + 2·comprimento` passos sem comer. Dois "
                  "estados visualmente idênticos, um com fome 5 e outro com fome 105, "
                  "valem coisas diferentes — e a rede não tem como saber. Aqui o sexto "
                  "canal traz `fome / limite`, e a pergunta é **quanto** isso vale: o "
                  "PPO já fecha ~90% de vitória cego para ela, então a hipótese é que o "
                  "ganho seja pequeno e apareça na *eficiência* (passos até 40 pontos), "
                  "não no teto. Compare com `01_ppo` **na mesma semente**: é a única "
                  "diferença entre os dois. Esta execução nasce `comparable=False` — ela "
                  "muda a entrada da rede e não pode dividir eixo com as curvas de 5 "
                  "canais.",
    },
    {
        "arquivo": "10_lbc.ipynb",
        "titulo": "LBC — controle de comportamento aprendido",
        "modulos": ["snakeai/bandit.py", "snakeai/agents/ppo.py",
                    "snakeai/agents/lbc.py"],
        "agente": "LBC",
        "config": "LBCConfig",
        "resumo": "O único dos dez em que a exploração é **escolhida** em vez de "
                  "agendada. Nos outros, o ε, o coeficiente de entropia e o σ da rede "
                  "ruidosa descem numa reta decidida antes do treino começar; aqui o "
                  "comportamento é uma mistura de Boltzmann sobre uma população de três "
                  "políticas, e um bandit UCB escolhe a mistura olhando o retorno que "
                  "cada uma rendeu.\n\n"
                  "Como o comportamento não é nenhuma das políticas treinadas, os dados "
                  "são off-policy por construção e o update usa **V-trace**. Compare com "
                  "`01_ppo` na mesma semente: mesma rede, mesmo ambiente, mesmo γ na "
                  "política avaliada — a diferença entre as curvas é o preço (ou o "
                  "prêmio) de trocar exploração agendada por exploração selecionada. "
                  "Ver `docs/LBC.md` para os três desvios declarados em relação ao paper.",
    },
    {
        "arquivo": "89_lbc_bala_de_ouro.ipynb",
        "titulo": "LBC — A Bala de Ouro (Rumo aos 90+)",
        "modulos": ["snakeai/bandit.py", "snakeai/agents/ppo.py",
                    "snakeai/agents/lbc.py"],
        "agente": "LBC",
        "config": "LBCConfig",
        "param_braco": "lbc_ouro",
        "celulas_extra": [{"md": ENSAIO_LBC_MD, "codigo": ENSAIO_LBC_CODE,
                           "titulo": "Ensaio"}],
        "resumo": "Neste notebook, aplicamos o algoritmo 'Bala de Ouro' que ajusta a "
                  "política para ser mais paciente no endgame, com entropia relaxada."
    },
    {
        "arquivo": "90_lbc_populacao.ipynb",
        "titulo": "LBC — a população vale o que custa?",
        "modulos": ["snakeai/bandit.py", "snakeai/agents/ppo.py",
                    "snakeai/agents/lbc.py"],
        "agente": "LBC",
        "config": "LBCConfig",
        "param_braco": "lbc",
        "celulas_extra": [{"md": ENSAIO_LBC_MD, "codigo": ENSAIO_LBC_CODE,
                           "titulo": "Ensaio"}],
        "resumo":
            "Não é aqui que se roda o LBC — o agente oficial é o `10_lbc`. Aqui se mede a "
            "peça de que ele mais depende e que três execuções seguidas mostraram ser a "
            "mais frágil: a **população de políticas**.\n\n"
            "**Como rodar.** Escolha o `BRACO` e compare com `10_lbc` **na mesma "
            "semente** — o `sufixo_variante` mantém os braços separados na arena. O "
            "padrão é `bala_lr_menor`: a `bala_de_prata` mais a única correção que o "
            "ensaio dela pediu.\n\n"
            "---\n\n"
            "### Onde estamos\n\n"
            "| execução | score | atualizações | o que mudou |\n"
            "|---|---|---|---|\n"
            "| antes das correções | 0,57 | 39.168 | — |\n"
            "| `10_lbc` corrigido | 38,82 | 3.524 | τ padronizado, região de confiança, bandit |\n"
            "| `H_shaping` | 42,77 | 9.523 | `lr` 1e-4, eixo `RS` de `H` devolvido |\n"
            "| **PPO** | **81,51** | **38.374** | — |\n"
            "| PPO com orçamento esparso | 64,56 | ~2.400 | o controle que importa |\n\n"
            "A última linha é a que dói: o PPO com **um quarto** das atualizações do LBC "
            "faz 22 pontos a mais. O orçamento é handicap, mas não é a história toda.\n\n"
            "### A autópsia do `H_shaping`\n\n"
            "Medido no modelo treinado, cada cabeça jogando **sozinha e gulosa**:\n\n"
            "| | γ | shaping | score sozinha | fome |\n"
            "|---|---|---|---|---|\n"
            "| π0 | 0,990 | 1,0 sempre | 31,95 | 0% |\n"
            "| π1 (a avaliada) | 0,995 | 0,5 → 0 em 25% | 38,33 | 5% |\n"
            "| **π2** | 0,999 | **0,0** | **2,03** | **99%** |\n\n"
            "**π2 aprendeu a andar em círculo.** Com γ = 0,999 e nenhum sinal denso para "
            "achar comida, *não terminar* vale mais que jogar: a colisão custa −1 agora e "
            "a fome custa −0,5 daqui a mil passos, descontado para −0,18. Ela não era "
            "\"paciente competente\" — era uma política que desistiu. E sob `ω` quase "
            "uniforme, ela assinava um terço de cada ação.\n\n"
            "O `valor_relativo_pior` marcava 0,73 e parecia saudável, porque `V₂` **estava "
            "certo**: circular realmente vale mais que morrer sob aquele γ. Só o retorno "
            "não descontado denuncia, e é ele que o bandit mede — daí o instrumento novo "
            "`competencia_pior_membro`.\n\n"
            "E misturar piorava monotonicamente (comportamento amostrado, τ = 2,4):\n\n"
            "| `ω` | score |\n|---|---|\n"
            "| só π1 (o caso Agent57) | 33,25 |\n"
            "| π0 + π1 | 31,66 |\n"
            "| uniforme (o híbrido do §4.1) | 21,98 |\n"
            "| π1 + π2 | 15,95 |\n\n"
            "### O que a bala de prata junta\n\n"
            "1. **População competente** — shaping nunca zero (0,35 até 70% do orçamento) "
            "e γ 0,997 em vez de 0,999, para que \"não jogar\" deixe de ser ótimo.\n"
            "2. **O bandit pode dizer \"só π_i\"** — `concentracao_omega` 9 → 49. O "
            "padrão concentrado é uma Dirichlet(1 + c·e_i): com c = 9 a média é "
            "(0,083 / 0,833 / 0,083), ou seja o braço **mais** concentrado que existe "
            "ainda mistura 16,7% das outras duas. O paper diz que `ω` one-hot recupera o "
            "Agent57 como caso especial; aqui esse caso era inatingível. Medido: c = 9 "
            "rende 26,7 e c = 49 rende 31,6.\n"
            "3. **O KL é cobrado de quem o gastou** (`kl_por_politica`) — antes a média "
            "sobre as três abortava a atualização inteira, e a avaliada perdia o passo por "
            "causa da vizinha.\n\n"
            "O que amarra os três: `divergencia_populacao` chegou a **13,8 nats**, quase "
            "toda produzida pela membro morta. Três objetivos irreconciliáveis num tronco "
            "compartilhado significam KL subindo rápido, freio disparando cedo e treino "
            "pela metade. **Consertar a população é consertar o orçamento** — em bancada "
            "reduzida a divergência cai de 4,9 para 1,3 e as atualizações voltam de 98 "
            "para 128 de 128.\n\n"
            "### Uma hipótese que morreu, e vale registrar\n\n"
            "O bandit escolhe a faixa de topo de τ (`[2, 4]`) em 92% das iterações, o que "
            "parecia teto de espaço apertando. Não é: medido no modelo treinado, o score "
            "do comportamento é 31,3 em τ = 4 e **não sobe** em 8, 16 ou 32. `tau_max = 4` "
            "está no lugar certo, e o bandit está lá porque quer.\n\n"
            "### Como ler o resultado\n\n"
            "| se… | a leitura é… |\n"
            "|---|---|\n"
            "| `fiel_ao_paper` sai da banda [24,8 – 61,4] | pelo menos um dos três "
            "desvios era o problema; rode `H1`/`H2`/`H3` para saber qual |\n"
            "| `H1_troncos_livres` recupera o orçamento **e** o score | a Assumption 1 "
            "não era detalhe: três cabeças num tronco só brigam, e a briga custava metade "
            "das atualizações |\n"
            "| `H1` recupera o orçamento e **não** o score | o conflito de gradiente era "
            "real mas não era o gargalo — e aí o orçamento nunca foi a história |\n"
            "| `H2_novidade` > `bala_de_prata` | o `RS` como shaping era o erro: guiar não "
            "é explorar, e a população precisa de diversidade de *objetivo*, não de guia |\n"
            "| `H3_populacao_de_bandits` reduz a variância entre execuções | o bandit único "
            "era ponto único de falha — foi qual braço ele fixou que separou 61,35 de "
            "24,82 na mesma semente |\n"
            "| nada sai da banda | o LBC não transfere para este domínio, e aí a linha da "
            "arena é essa, com a variância como manchete |\n"
            "| `bala_lr_menor` recupera o orçamento e ganha | passo menor comprou passos, "
            "como já tinha acontecido de 3e-4 para 1e-4 |\n"
            "| `bala_lr_menor` **não** recupera o orçamento | o passo não é o gargalo; "
            "rode `bala_lote_grande`, que troca atualizações por amostras — mas leia o "
            "aviso: com as amostras-gradiente igualadas, minilote pequeno ganhou em todas "
            "as medições (`01_ppo` 81,51 contra `96_ppo_orcamento_esparso` 64,56; e no "
            "LBC em bancada, 14,56 / 9,16 / 7,19 para minilote 128 / 512 / 1.024) |\n"
            "| `bala_de_prata` > `H_shaping` | a autópsia acertou; veja qual braço de "
            "atribuição perde para saber qual das três correções carregou |\n"
            "| `bala_sem_concentracao` ≈ `bala_de_prata` | o `ω` não era o gargalo |\n"
            "| `bala_kl_medio` ≈ `bala_de_prata` | a contabilidade do freio não era o "
            "gargalo — confira `atualizacoes` nos dois |\n"
            "| `bala_aleatoria` ≈ `bala_de_prata` | o mérito é do espaço, não do bandit: "
            "a parte *learnable* não fez nada neste domínio |\n"
            "| `pop1` ≥ `bala_de_prata` | a população não paga o que custa **aqui**, com "
            "nenhum eixo — e o LBC neste domínio é o `ψ` sozinho |\n\n"
            "Quatro números no registro respondem sem forense de checkpoint: "
            "**`competencia_pior_membro`** (perto de zero = membro morto), "
            "**`ganho_da_mistura`** (abaixo de 1 = o mapeamento híbrido está custando, não "
            "rendendo), **`divergencia_populacao`** e **`atualizacoes`**.",
    },
    {
        "arquivo": "11_soap.ipynb",
        "titulo": "SOAP — opções discretas para uma observação que não é markoviana",
        "modulos": ["snakeai/agents/ppo.py", "snakeai/agents/soap.py"],
        "agente": "SOAP",
        "config": "SOAPConfig",
        "resumo": "A observação do contrato tem 5 canais e **nenhum deles é a fome**, "
                  "enquanto o limite é `100 + 2·comprimento` passos sem comer: dois "
                  "estados visualmente idênticos, um com fome 5 e outro com fome 105, "
                  "valem coisas diferentes. O `97_ppo_canal_de_fome` tentou resolver "
                  "isso pela observação e custou a comparabilidade — sem ganho. O SOAP "
                  "tenta pela **memória**: uma opção latente discreta que atravessa os "
                  "passos, dentro dos mesmos 5 canais.\n\n"
                  "São `Z = 4` sub-políticas, uma política de troca `π_ψ(z\'|s,a,z)` e "
                  "uma crença `ζ_t` atualizada pelo filtro para a frente. A vantagem que "
                  "treina a troca é a *Generalized Option Advantage*, uma recursão para "
                  "trás que substitui a retropropagação pelo tempo.\n\n"
                  "**O controle vem embutido:** com `n_opcoes=1` o SOAP é literalmente o "
                  "PPO — `ζ ≡ 1`, `A^GOA = A^GAE`, mesma perda com clipping — e "
                  "`tests/test_soap.py` prova as igualdades numericamente. Compare com "
                  "`01_ppo` na mesma semente. Ver `docs/SOAP.md` para o que olhar quando "
                  "as opções colapsarem.",
    },
    {
        "arquivo": "09_dreamerv3.ipynb",
        "titulo": "DreamerV3 — treinar dentro de um modelo do mundo",
        "modulos": ["snakeai/memory/sequencia.py", "snakeai/nets/dreamer.py",
                    "snakeai/agents/dreamerv3.py"],
        "agente": "DreamerV3",
        "config": "DreamerV3Config",
        "resumo": "O único dos três algoritmos com modelo que não busca nada na hora de "
                  "agir: o modelo serve "
                  "para **treinar**, em rollouts imaginados. symlog, two-hot, KL "
                  "balanceada e free bits são o que dispensam ajuste por ambiente. "
                  "É o mais caro por passo de ambiente — comece com `dreamer_tiny`.",
    },
    {
        "arquivo": "91_dreamerv3_ablacoes.ipynb",
        "titulo": "DreamerV3 — o que sobrou do paper",
        "modulos": ["snakeai/memory/sequencia.py", "snakeai/nets/dreamer.py",
                    "snakeai/agents/dreamerv3.py"],
        "agente": "DreamerV3",
        "config": "DreamerV3Config",
        "param_braco": "dreamer",
        "resumo":
            "Este notebook **acrescenta** fidelidade ao padrão, como o "
            "`92_muzero_ablacoes` — e ao contrário do `93_alphazero_ablacoes`, que "
            "remove. O `09_dreamerv3` já é a versão consertada: a comparação linha a "
            "linha com a implementação de referência em TF/Keras "
            "([`sven1977/dreamer_v3`](https://github.com/sven1977/dreamer_v3)) achou "
            "seis desvios, e corrigi-los levou a curva de **36,98 para 64,37** — de "
            "último colocado da arena para o meio da tabela. O que sobra são quatro "
            "itens do paper que ficaram de fora, e dois eixos de orçamento que são "
            "desvio declarado.\n\n"
            "---\n\n"
            "### O que a execução de 64,37 deixou em aberto\n\n"
            "| | 1 M | 2 M | 3 M | 4 M | 4,5 M | 4,75 M | 5 M |\n"
            "|---|---|---|---|---|---|---|---|\n"
            "| **eval** | 27,37 | 43,07 | 51,68 | 54,07 | 62,39 | **64,89** | 64,37 |\n\n"
            "O último milhão rende **+10,3 pontos** — quase o dobro dos +5,2 da execução "
            "anterior — e não dobra. A curva continua limitada por otimização, não por "
            "convergência, e é por isso que `razao32` está na lista mesmo não sendo um "
            "item de fidelidade.\n\n"
            "### `clip1000` — o único braço com medida direta\n\n"
            "A referência clipa a **norma global** do modelo do mundo em `1000` e a do "
            "ator e do crítico em `100` (`run_experiment.py:246-250`). Aqui os três "
            "usavam 100, herdado de quando o `clipnorm` do Keras era por tensor e o "
            "limite estava inativo — trocar para norma global ligou o limite e deixou o "
            "número errado. Medido no tamanho de lote do contrato, 24 atualizações:\n\n"
            "| rede | mín | mediana | máx | acima de 100 |\n"
            "|---|---:|---:|---:|---:|\n"
            "| modelo do mundo | 277,5 | **384,1** | 648,6 | **100%** |\n"
            "| ator | 0,1 | 0,2 | 0,3 | 0% |\n"
            "| crítico | 1,4 | 2,6 | 3,7 | 0% |\n\n"
            "Ou seja: **todo** passo do modelo do mundo sai escalado por ~0,26, e o ator "
            "e o crítico nunca chegam perto do limite deles. A partir desta versão o "
            "registro grava `norma_modelo`, `norma_ator` e `norma_critico` — a norma "
            "**antes** do corte —, então a próxima execução responde isso sozinha.\n\n"
            "### `latente32x32` — o braço caro\n\n"
            "Na referência o latente é **32 × 32 em todos os tamanhos regulares**, de "
            "XXS a XL (`utils/model_dimensions.py`); só `h`, a largura densa e o "
            "multiplicador da CNN escalam. O `dreamer_small` daqui encolheu o latente "
            "junto com o resto, para 16 × 16. Isto sai de 256 para 1.024 dimensões de "
            "`z` e leva `dim_estado` de 512 para 1.280 — mais caro que os outros três "
            "somados, e o único que muda a contagem de parâmetros.\n\n"
            "### O que **não** está aqui, e por quê\n\n"
            "Três desvios ficaram de fora de propósito, porque cada um tem uma medição "
            "deste repositório por trás e reverter seria desfazer um conserto: a "
            "verossimilhança **Bernoulli** nos três canais binários (acerto do canal de "
            "comida de 1,2% para 78%), as cabeças de recompensa e continuação "
            "**condicionadas à ação** (o ambiente congela a cabeça na morte, e a "
            "observação terminal é idêntica à anterior), e o encoder **sem stride** "
            "(num 10×10, subamostrar apaga o tabuleiro). Estão em "
            "[`docs/DREAMERV3.md`](https://github.com/voaneves/snake-arena/blob/main/"
            "docs/DREAMERV3.md) §7.2.\n\n"
            "Comparar sempre com `09_dreamerv3` na **mesma semente**.",
    },
    {
        "arquivo": "14_asingd.ipynb",
        "titulo": "ASINGD — gradiente natural sem inverter nada",
        "modulos": ["snakeai/kfac.py", "snakeai/agents/ppo.py", "snakeai/agents/a2c.py",
                    "snakeai/agents/acktr.py", "snakeai/agents/asingd.py"],
        "agente": "ASINGD",
        "config": "ASINGDConfig",
        "resumo": "O terceiro degrau da família de segunda ordem deste repositório, e o "
                  "primeiro que não paga `O(d³)`. O `08_acktr` inverte `A` e `G` por "
                  "Cholesky; o `12_acektr` as decompõe em autovetores com `eigh`. O "
                  "SINGD (Lin et al., ICML 2024, [arXiv:2312.05705]"
                  "(https://arxiv.org/abs/2312.05705)) **não faz nem uma coisa nem "
                  "outra**: ele guarda os fatores da inversa, `K Kᵀ ≈ (A + λI)⁻¹` e "
                  "`C Cᵀ ≈ (G + λI)⁻¹`, e os move no espaço tangente logarítmico da "
                  "álgebra de Lie das matrizes de precisão, onde a inversão vira uma "
                  "subtração:\n\n"
                  "```\n"
                  "K ← K (I - β₁ m_K)      Δ = K (Kᵀ ∇W C) Cᵀ\n"
                  "C ← C (I - β₁ m_C)\n"
                  "```\n\n"
                  "Parentetizado assim, o passo natural é quatro produtos matriciais e "
                  "nenhuma fatoração. Como não há decomposição a amortizar, o padrão "
                  "aqui é `inv_every=1` — os fatores nunca ficam velhos, que é "
                  "exatamente a queixa que o `12_acektr` levou três execuções para "
                  "diagnosticar (`docs/EKFAC.md` §3.2).\n\n"
                  "**Duas coisas que o K-FAC não tem.** A primeira é invariância de "
                  "escala: `(cA) ⊗ (G/c)` é a mesma aproximação, mas o amortecimento "
                  "estático `λI` do K-FAC deforma os dois lados de forma desigual. O "
                  "SINGD acopla os traços (`Tr(H_C) H_K`, `Tr(H_K) H_C`) e amortece com "
                  "`c² = λ Tr(CᵀC)`, o que torna a atualização estritamente invariante. "
                  "Desacoplar esses traços é o `singd_mode='ikfac'`, e o Teorema 1 do "
                  "paper prova que ele recupera o K-FAC amortecido a menos de `O(β₁²)` "
                  "— K-FAC bit a bit, sem inverter nada. A segunda é estrutura: o espaço "
                  "tangente é fechado sob produto, então `structure='diag'` sai em "
                  "`O(d_in + d_out)` de memória (gradiente natural com a pegada do AdamW) "
                  "e `'tril'` em metade da densa. Os três presets estão em "
                  "`ASINGDConfig.diagonal()`, `.triangular()` e `.ikfac()`.\n\n"
                  "**O que ele herda, e por que isso importa para a comparação.** Tudo o "
                  "mais é o `08_acktr` sem uma vírgula de diferença: mesmo A2C, mesmo "
                  "GAE(λ), mesma região de confiança `η = min(lr_max, √(2·kl_max/Δᵀ∇))` "
                  "e a mesma calibração debiasada da KL que o ACEKTR validou "
                  "(`kl_cal_debias=True`, `kl_fator_inicial=15`). A única troca é o "
                  "pré-condicionador — é isso que faz a diferença entre as três curvas "
                  "medir curvatura, e não implementação.\n\n"
                  "**O que as três sementes deram.** `asingd/resnet_small` fechou em "
                  "**82,42 · 74,06 · 66,66** (média 74,38) contra 79,53 do ACKTR e 78,77 "
                  "do ACEKTR — dentro da faixa das outras duas, e com a **mesma fome "
                  "residual** (0,5% · 0,5% · 1,1%), que é o sinal de que a região de "
                  "confiança continua fazendo o trabalho dela. A dispersão é o assunto: "
                  "a semente 0 encheu 64,9% dos tabuleiros e a semente 2, nenhum, com "
                  "score médio 15 pontos abaixo. O passo no espaço de Lie é normalizado "
                  "por `β / max(1, ‖m‖_∞)` justamente para não explodir, e nenhuma das "
                  "três divergiu; o que separa as pontas é onde a política parou, não a "
                  "estabilidade do pré-condicionador.\n\n"
                  "**Dois números para olhar antes do score.** `singd_norma_k` e "
                  "`singd_norma_c` são as normas médias dos fatores da inversa: elas "
                  "crescem enquanto a curvatura medida encolhe, e travar as duas perto "
                  "do valor inicial `λ^(-1/4)` significa que `lr_cov` está pequeno "
                  "demais para os fatores saírem do lugar. `kl_entregue` é a mesma da "
                  "família — se ela descolar do `kl_max` pedido, o problema é a "
                  "calibração, não o SINGD. Ver `docs/SINGD.md`.",
    },
]

RE_IMPORT_RELATIVO = re.compile(r"^from\s+\.+[\w.]*\s+import\s+")
RE_FUTURE = re.compile(r"^from\s+__future__\s+import\s+")


def _limpa(fonte, caminho):
    """Remove imports relativos e docstring de módulo, mantendo o resto intacto.

    O import relativo pode ocupar várias linhas, e não necessariamente com o parêntese
    sozinho no fim::

        from ..kfac import (KFac, captura_kfac,
                            perda_fisher_gaussiana)

    Por isso a continuação é detectada **contando parênteses**, não olhando se a linha
    termina em `(`. A versão anterior olhava só o fim da linha, deixava a segunda linha
    órfã e o notebook nascia com `IndentationError` — e o gerador não reclamava, porque
    ele não compila o que gera.
    """
    linhas = fonte.splitlines()
    saida, abertos = [], 0
    for linha in linhas:
        if abertos > 0:
            abertos += linha.count("(") - linha.count(")")
            continue
        if RE_IMPORT_RELATIVO.match(linha.strip()):
            # `from ..x import y as z` não pode ser simplesmente removido: no notebook o
            # módulo inlinado define `y`, nunca `z`, e a ligação do apelido morava só no
            # import. O resultado é um `NameError` que só aparece quando aquela linha
            # roda — no caso que motivou isto, no fim de um treino de 5 M passos.
            if re.search(r"\bimport\b.*\bas\b", linha):
                raise ValueError(
                    f"{caminho}: import relativo com apelido não sobrevive ao "
                    f"achatamento do notebook:\n    {linha.strip()}\n"
                    "  Importe sem `as`, ou renomeie a função na origem."
                )
            abertos = linha.count("(") - linha.count(")")
            continue
        # `from __future__` só é válido na PRIMEIRA linha do arquivo; com N módulos
        # concatenados, a partir do segundo vira SyntaxError. Sai daqui e volta uma vez
        # só, no topo do bloco gerado.
        if RE_FUTURE.match(linha.strip()):
            continue
        saida.append(linha)
    corpo = "\n".join(saida).strip()
    return f"# --- {caminho} ---\n{corpo}\n"


def fonte_combinada(modulos):
    partes = ["from __future__ import annotations"]
    for m in modulos:
        with open(os.path.join(RAIZ, m), encoding="utf-8") as f:
            partes.append(_limpa(f.read(), m))
    return "\n\n".join(partes)


def _hash(texto):
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]


def _md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.splitlines(True)}


def _code(texto, titulo=None):
    if titulo:
        texto = f"# @title {titulo}\n{texto}"
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": texto.splitlines(True)}


def monta_notebook(spec, usuario="voaneves", repo="snake-arena"):
    #: O tronco que o `@param REDE` nasce escolhendo. `resnet_small` para doze dos treze —
    #: é o eixo de comparação do repositório. O MEME e o DreamerV3 rodam o tronco **deles**
    #: no braço principal, porque nos dois o tronco é parte do algoritmo: o `C1` do MEME é
    #: uma NFNet sem camadas de normalização, e trocá-la pelo tronco do contrato apagaria
    #: um dos sete consertos que o paper mede.
    #:
    #: Linhas de configuração específicas de uma variante — o que faz o `98` ser o `08`
    #: com uma chave a mais, em vez de um agente novo. `""` para todos os outros.
    extra = spec.get("extra_cfg", "")
    if extra and not extra.endswith("\n"):
        extra += "\n"
    #: Código inserido **antes** do `cfg = ...`, na célula de parâmetros. Existe para o
    #: notebook de ablações, onde um `@param` escolhe o braço e o dicionário do braço
    #: precisa existir antes de ser desempacotado dentro do config.
    pre = spec.get("pre_cfg", "")
    if pre and not pre.endswith("\n"):
        pre += "\n"
    if spec.get("param_braco"):
        # A lista do @param e o dicionário do notebook são duas escritas da mesma coisa e
        # moram em constantes diferentes; sem esta conferência, acrescentar um braço só
        # num dos lados produz um dropdown com uma opção que estoura em `BRACOS[BRACO]`
        # — e só na hora de rodar, no Colab, depois de a célula do núcleo carregar.
        lista, padrao, pre_bracos = ABLACOES[spec["param_braco"]]
        _ns = {}
        exec(pre_bracos.split("print(")[0], _ns)                # noqa: S102
        if set(_ns["BRACOS"]) != set(lista):
            raise ValueError(
                f"a lista e o dicionário de braços do {spec['param_braco']} divergiram: "
                f"só na lista {sorted(set(lista) - set(_ns['BRACOS']))}, "
                f"só no dicionário {sorted(set(_ns['BRACOS']) - set(lista))}")
        if padrao not in lista:
            raise ValueError(f"braço padrão {padrao!r} não está na lista")
        # a mesma conferência para os braços que a célula de diagnóstico pula: um nome
        # errado ali não estoura, só faz o braço voltar a ser medido com a calibração
        # desligada e virar um duplicado silencioso do `controle` na tabela
        so_treino = ABLACOES_SO_TREINO.get(spec["param_braco"], ())
        if set(_ns.get("BRACOS_SO_TREINO", ())) != set(so_treino):
            raise ValueError(
                f"os braços só-de-treino do {spec['param_braco']} divergiram: "
                f"gerador {sorted(so_treino)} × notebook "
                f"{sorted(_ns.get('BRACOS_SO_TREINO', ()))}")
        if set(so_treino) - set(lista):
            raise ValueError(
                f"braço só-de-treino fora da lista: {sorted(set(so_treino) - set(lista))}")
        braco_param = ('\n' + f'BRACO = "{padrao}"  # @param ['
                       + ", ".join(f'"{k}"' for k in lista) + "]")
        pre = pre_bracos
        extra = "    **BRACOS[BRACO],\n    sufixo_variante=f\"_{BRACO}\",\n"
    else:
        braco_param = ""
    modulos = NUCLEO + [m for m in spec["modulos"] if m not in NUCLEO]
    fonte = fonte_combinada(modulos)
    marca = _hash(fonte)
    agente, config = spec["agente"], spec["config"]
    caminho_colab = (f"https://colab.research.google.com/github/{usuario}/{repo}"
                     f"/blob/main/notebooks/{spec['arquivo']}")

    celulas = [
        _md(f"""# snake-arena · {spec['titulo']}

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({caminho_colab})

{spec['resumo']}

**Este notebook é autocontido.** Não precisa clonar nada: o ambiente, a rede, o protocolo
de avaliação e o agente estão todos aqui dentro. O código do núcleo é **gerado a partir do
pacote** ([`{usuario}/{repo}`](https://github.com/{usuario}/{repo})) e é byte a byte igual
em todos os notebooks — é isso que torna as curvas comparáveis.

`Runtime → Change runtime type → GPU (T4)` antes de rodar.

Assinatura do código gerado: `{marca}`
"""),
        _code("""import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json, math, time, glob, csv, platform, subprocess, sys, shutil, argparse
from dataclasses import dataclass, field, asdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers, ops, regularizers

print("TensorFlow", tf.__version__, "| Keras", keras.__version__,
      "| backend", keras.backend.backend())
GPUS = tf.config.list_physical_devices("GPU")
print("GPU:", GPUS or "nenhuma — vai rodar em CPU, muito mais lento")
for g in GPUS:
    tf.config.experimental.set_memory_growth(g, True)
""", "Ambiente"),
        _md(f"""## O núcleo, gerado a partir do pacote

A célula abaixo é **gerada**. Editá-la aqui não muda o repositório e faz o teste
`tests/test_notebooks.py` acusar divergência — o que é de propósito: é o que garante que
os {len(NOTEBOOKS)} notebooks rodem exatamente o mesmo jogo, com a mesma régua.

Para mudar algo aqui, mude no pacote e rode `python tools/gerar_notebooks.py`.
"""),
        # A assinatura vai como **constante**, não só como comentário: `record._ambiente`
        # a lê do namespace do notebook e grava em `meta["assinatura_pacote"]`. No Kaggle
        # não há clone git, e sem isso a curva nasce sem procedência nenhuma.
        _code(f"{MARCA_INICIO}\n# assinatura: {marca}\n\n{fonte}\n\n"
              f'ASSINATURA_PACOTE = "{marca}"\n\n{MARCA_FIM}'),
        _md(f"""## Configuração

Os padrões abaixo são os do **contrato**: tabuleiro 10×10, 5 M passos de orçamento,
avaliação de 1.000 episódios com semente 123. Mexer neles é legítimo para experimentar,
mas o resultado só entra na arena se o contrato for respeitado — o `Recorder` recusa
qualquer outra coisa e diz o motivo.
"""),
        _code(f"""SEMENTE = 0        # @param {{type:"integer"}}
PASSOS = 5000000   # @param {{type:"integer"}}
REDE = "{spec.get('rede_padrao', 'resnet_small')}"  # @param ["resnet_tiny", "resnet_small", "resnet_base", "nfnet_tiny", "nfnet_small", "nfnet_base", "cnn_rainbow", "cnn_alphazero", "cnn_vgg", "cnn_vgg_dropout", "cnn_vgg_sem_pool"]{braco_param}

# Armazenamento: nada para configurar. Detecta Colab, Kaggle ou máquina local e escolhe a
# pasta que **persiste** em cada um — Drive, /kaggle/working ou o diretório atual. Se a
# montagem do Drive falhar, avisa e segue, em vez de parar.
PASTA = pasta_de_trabalho()

# No Kaggle a sessão nova nasce com /kaggle/working vazio: o que sobreviveu está montado
# somente-leitura em /kaggle/input. Isto traz os checkpoints de volta — e nunca sobrescreve
# um checkpoint desta sessão, senão o treino andaria para trás.
semear_checkpoints(os.path.join(PASTA, "checkpoints"))

{pre}cfg = {config}(
    seed=SEMENTE,
    net=REDE,
    total_steps=PASSOS,
{extra}    ckpt_dir=os.path.join(PASTA, "checkpoints"),
    runs_dir=os.path.join(PASTA, "runs"),
)
print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))""", "Parâmetros"),
        #: Células específicas de um notebook, inseridas entre a configuração e o treino.
        #: Hoje só o `93` usa: a célula de ensaio, que é o que separa "descobri um NaN em
        #: dois minutos" de "descobri um NaN na sexta hora".
        *[c for extra in spec.get("celulas_extra", [])
          for c in (_md(extra["md"]), _code(extra["codigo"], extra.get("titulo")))],
        _md("""## Treino

**Retomável, e é requisito, não conveniência.** Um treino de 5 M passos não cabe numa
sessão gratuita sem cair pelo menos uma vez. Rode a célula de novo e ela continua do último
checkpoint.

* **Colab** — os checkpoints vão para o Drive e sobrevivem à queda da sessão.
* **Kaggle** — `/kaggle/working` vira a **saída** desta versão. Para continuar depois:
  *Save Version → Save & Run All* (roda headless, sem aba aberta), e na execução seguinte
  *Add Input → Your Work → Notebook Output* apontando para esta. A célula de parâmetros
  recupera os checkpoints sozinha.
"""),
        _code(f"""agente = {agente}(cfg)
if agente.retomar("last"):
    print("retomando do checkpoint")
print("parâmetros:", f"{{agente.model.count_params():,}}")

registro = agente.train(verbose=True)""", "Treinar"),
        _md("""## Veredito — os dois modelos

Duas perguntas diferentes, dois números:

* **`last`** — o modelo do último passo. É ele que entra na curva e na arena, porque é o
  estado final do algoritmo, instabilidade inclusa.
* **`best`** — o melhor checkpoint já visto. É ele que você levaria para o jogo.

Os dois existem porque **RL profundo não melhora monotonicamente**: fora do caso tabular
não há garantia nenhuma, e uma execução pode terminar pior do que já esteve. Na primeira
execução longa do ACKTR, 8 das 21 avaliações tinham um checkpoint anterior melhor que o
modelo daquele momento — numa delas, 21,7 pontos melhor.

Dentro de cada um, três regimes: piso aleatório, política pura e política com o filtro de
segurança. Se a coluna do meio não estiver bem acima do piso, não aprendeu — e aí o
problema é hiperparâmetro ou tempo de treino, não código.
"""),
        _code("""print("=== last · modelo do último passo (é o que entra na arena) ===")
_fome = getattr(agente.env, "canal_fome", False)
resultado = verdict(agente.politica(), episodes=1000, canal_fome=_fome)
print(format_verdict(resultado))

melhor = agente.modelo_melhor()
if melhor is not None:
    print()
    print(f"=== best · checkpoint do passo "
          f"{registro.record.melhor.get('global_step', 0):,} ===")
    _guardado, agente.model = agente.model, melhor
    try:
        print(format_verdict(verdict(agente.politica(), episodes=1000,
                                     canal_fome=_fome)))
    finally:
        agente.model = _guardado

fig, _ = plot_run(registro.record)
plt.show()""", "Veredito"),
        #: Células que entram DEPOIS do veredito — hoje só a coluna com busca, dos agentes
        #: que buscam na hora de agir. Ela lê `resultado` e `registro`, então tem que vir
        #: depois do veredito e antes do zip.
        *[c for extra in spec.get("celulas_pos_veredito", [])
          for c in (_md(extra["md"]), _code(extra["codigo"], extra.get("titulo")))],
        _md("""## O agente jogando

Um GIF vale mais que a curva para entender *como* o agente perde. Morrer preso no próprio
corpo e morrer de fome dão a mesma linha no gráfico e são problemas completamente
diferentes.
"""),
        _code("""from IPython.display import Image, display

# Os GIFs já existem: `AgentBase.artefatos()` os gera no fim do treino, com a mesma
# política e as mesmas sementes, **dentro da pasta da execução**. Renderizar de novo aqui
# só criava uma segunda cópia na raiz da pasta de trabalho — mesmo modelo, mesmo resultado,
# nome diferente. Aqui se exibe o que já está gravado; se faltar (`salvar_gif=False`, ou
# uma falha na hora), renderiza-se **ali**, ao lado do `history.json`, e nunca na raiz.
PASTA_EXECUCAO = os.path.dirname(registro.save(skip_validation=True))
_ARTEFATOS = registro.record.meta.get("artefatos", {})

for semente in (7, 21, 42):
    _info = _ARTEFATOS.get(f"gif_s{semente}") or {}
    _caminho = _info.get("caminho")
    if _caminho and os.path.exists(_caminho):
        print(f"last · semente {semente}: score {_info['score']}, "
              f"terminou por {_info['fim']}")
    else:
        _caminho, _score, _motivo = render_episode(
            agente.politica(),
            caminho=os.path.join(PASTA_EXECUCAO, f"episodio_s{semente}.gif"),
            seed=semente, canal_fome=getattr(agente.env, "canal_fome", False))
        print(f"last · semente {semente}: score {_score}, terminou por {_motivo}")
    display(Image(filename=_caminho))""", "GIF"),
        _md("""## Exportar — os dois

`.keras` para retomar treino, TFLite fp16/int8 para embarcar no jogo. A paridade de **ação**
contra o `.keras` é conferida — diferença numérica de quantização é aceitável, ação
diferente não é.

A conferência é pulada quando a política **tem memória** (o SOAP, com a crença de opção; o
DreamerV3, com o latente do modelo do mundo). Não é um detalhe de implementação: um
`.tflite` que recebe só a observação não consegue reproduzir uma política cuja ação depende
de estado interno, então "as ações batem" seria uma afirmação sobre outra coisa. Os arquivos
continuam sendo gerados e medidos; o que não se afirma é a paridade.

Exporta `last` **e** `best`, em pastas separadas. Exportar é para usar, e o que você leva
para o jogo é o melhor; mas o `last` vai junto porque é ele que corresponde ao número da
arena, e misturar os dois é como se perde a rastreabilidade entre o gráfico e o arquivo.
"""),
        _code("""relatorios = {}
# `apos_passo` é o contrato das políticas com memória (ver `snakeai/eval.py`). Quem o
# expõe não pode ter a paridade de ação conferida contra um `.tflite` sem estado.
_COM_MEMORIA = hasattr(agente.politica(), "apos_passo")
if _COM_MEMORIA:
    print("política com memória: TFLite exportado, paridade de ação não conferida")

# O destino é a **pasta da execução**, e não uma pasta de trabalho ao lado. Ver a nota
# "Onde ficou o resultado", abaixo: `runs/<algo>/<variante>/seed<N>/` é o repositório de
# resultados daquela execução, e o que não estiver lá não existe para quem a receber.
relatorios["last"] = export_model(
    agente.model, out_dir=os.path.join(PASTA_EXECUCAO, "export", "last"),
    validar=not _COM_MEMORIA)

_melhor = agente.modelo_melhor()
if _melhor is not None:
    relatorios["best"] = export_model(
        _melhor, out_dir=os.path.join(PASTA_EXECUCAO, "export", "best"),
        validar=not _COM_MEMORIA)

print(json.dumps(relatorios, indent=2, ensure_ascii=False))""", "Exportar"),
        _md("""## Onde ficou o resultado

O `history.json` da execução vai para `runs/<algo>/<variante>/seed<N>/`, junto com a curva e
os GIFs. Essa pasta é o que entra na arena: coloque em `runs/` do repositório e rode
`python -m snakeai.arena --all`.

Ele carrega os dois resultados: `final` (o modelo do último passo, que é o número oficial)
e `melhor` (o melhor checkpoint, com o passo em que apareceu). Junto vão `modelos/last.keras`
e `modelos/best.keras` — a pasta é autossuficiente, quem a recebe consegue rodar o agente
sem depender de nada que ficou nesta máquina.

**Tudo o que a execução produziu está nessa pasta**, e isso inclui o `export/` com o
TFLite. Houve uma versão deste notebook em que ele ficava de fora, com o argumento de que
o `.tflite` é derivado dos mesmos `.keras` e duplicá-lo punha o mesmo modelo em três
formatos numa pasta que se versiona. O argumento estava errado no que importa: a pasta da
execução é o **registro** daquele resultado, e um artefato guardado noutro lugar é um
artefato perdido — some no fim da sessão do Kaggle, não entra no `.zip`, não chega a quem
recebe a pasta. Duplicação de bytes se resolve com `.gitignore`; artefato perdido, não.

Sobre versionar isso no GitHub: o registro vai (`history.json`, `curva.png` e os GIFs), os
**pesos não** — nem os `.keras`, nem os `.tflite`. Um `.keras` vai de 0,8 MB (`resnet_small`) a 6,7 MB (`cnn_rainbow` com dueling
e C51), e a arena inteira passa de 100 MB só de modelo — binário em git **nunca some do
histórico**, então cada re-execução deixaria mais uma cópia lá para sempre. O `.gitignore` já
tira `runs/**/*.keras` e `runs/**/*.npz`; o lugar deles é um *Release* do GitHub, que é feito
para binário e não entra no clone. Os arquivos continuam na sua pasta — o que muda é só o que
o git carrega.

    runs/<algo>/<variante>/seed<N>/
    ├── history.json          curva, config, `final`, `melhor`, procedência
    ├── README.md             o model card: o que tem aqui e como conferir
    ├── curva.png
    ├── episodio_s{7,21,42}.gif
    ├── modelos/              `{last,best}.keras` + `.npz` (pesos extras e otimizadores)
    │                         + `.json` (passo, curva, estado do agente)
    └── export/{last,best}/   `.tflite` fp16/int8 + o relatório de paridade
"""),
        _code("""CAMINHO_REGISTRO = registro.save(skip_validation=True)
print("registro:", CAMINHO_REGISTRO)

problemas = validate(registro.record)
print("entra na arena?" , "sim" if not problemas else "NÃO:")
for p in problemas:
    print("  -", p)

_f = registro.record.final.get("score_mean")
_m = registro.record.melhor.get("score_mean")
if _f is not None and _m is not None:
    print()
    print(f"last  {_f:.2f}   (passo {registro.record.steps()[-1]:,})")
    print(f"best  {_m:.2f}   (passo {registro.record.melhor.get('global_step', 0):,})")
    if _m > _f:
        print(f"→ a execução terminou {_m - _f:.2f} abaixo do melhor que já esteve. "
              "Normal: RL profundo não melhora monotonicamente.")""",
              "Conferir o contrato"),
        _md("""## Baixar o resultado

Um `.zip` só, com a pasta inteira da execução — registro, curva, GIFs e o modelo exportado.

**Um arquivo, e não vários downloads**, por dois motivos: o navegador bloqueia downloads
múltiplos disparados em sequência, e a pasta da execução só faz sentido inteira — o
`history.json` sem a curva e sem os GIFs perde metade do que ela responde.

A entrega muda com a plataforma, e o `.zip` existe nos dois casos:

* **Colab** — dispara o download pelo navegador, o que exige a aba aberta. Se ela não
  estiver, a célula imprime o caminho em vez de falhar: o download é conveniência, o
  arquivo é o resultado.
* **Kaggle** — não há o que disparar, e é por isso que ele aguenta execução headless: o
  que está em `/kaggle/working` aparece sozinho no painel **Output**, à direita, e é
  baixável de lá com a aba fechada.
"""),
        _code("""import shutil

PASTA_EXECUCAO = os.path.dirname(CAMINHO_REGISTRO)

# O `.zip` é a pasta da execução inteira, e nada é montado aqui: `history.json`,
# `README.md`, `curva.png`, os GIFs, `modelos/` e `export/` já foram escritos lá pelas
# células acima. Esta célula só empacota. Se algo que você esperava não estiver no `.zip`,
# o defeito é na célula que devia ter escrito na pasta — não aqui.
#
# O `README.md` é o caso que quase deu errado: ele nasce dentro de `registro.save()`, e o
# inventário dele sai de um `os.walk` da pasta. Se a última gravação fosse a primeira — a
# que abre a pasta —, ele listaria uma pasta sem GIF e sem `export/`. Quem o deixa correto
# é a célula "Conferir o contrato", que chama `registro.save()` **depois** do export; não
# mude essa ordem sem olhar aqui.
_nome = "_".join([registro.record.algo, registro.record.variant,
                  f"seed{registro.record.seed}"])
ZIP = shutil.make_archive(os.path.join(PASTA, _nome), "zip", PASTA_EXECUCAO)
print(f"{ZIP}  ({os.path.getsize(ZIP) / 1e6:.1f} MB)")
for _raiz, _, _arqs in os.walk(PASTA_EXECUCAO):
    for _a in sorted(_arqs):
        print("   ", os.path.relpath(os.path.join(_raiz, _a), PASTA_EXECUCAO))

entregar_arquivo(ZIP)""",
              "Baixar tudo num .zip"),
    ]

    # O gerador compila o que gera. Duas vezes um escape mal escrito virou uma quebra de
    # linha dentro de uma f-string e o notebook nasceu com `SyntaxError` — nas duas o
    # defeito só apareceu depois, porque `tests/test_notebooks.py` confere o arquivo em
    # disco e eu tinha gerado antes de rodar os testes. Falhar aqui é falhar cedo.
    for i, c in enumerate(celulas):
        if c["cell_type"] != "code":
            continue
        fonte = "".join(c["source"])
        try:
            compile(fonte, f"{spec['arquivo']}[{i}]", "exec")
        except SyntaxError as e:
            raise SyntaxError(
                f"{spec['arquivo']}: a célula {i} não compila ({e.msg}, linha {e.lineno}). "
                "Quase sempre é um `\\n` dentro de uma f-string do template — escreva "
                "`print()` numa linha separada em vez de escapar."
            ) from e

    return {
        "cells": celulas,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True,
                      "name": spec["arquivo"]},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "snake_arena": {"gerado_de": modulos, "assinatura": marca},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def gerar(destino="notebooks", check=False):
    os.makedirs(os.path.join(RAIZ, destino), exist_ok=True)
    divergentes = []
    for spec in NOTEBOOKS:
        nb = monta_notebook(spec)
        caminho = os.path.join(RAIZ, destino, spec["arquivo"])
        # `ensure_ascii=True` de propósito: o `.ipynb` sai **100% ASCII**, com os acentos
        # e os símbolos guardados como escapes JSON (`\u00e3`) em vez de bytes crus. O
        # conteúdo é idêntico — todo leitor de JSON desfaz o escape —, mas o arquivo passa
        # a atravessar intacto qualquer ferramenta que erre a codificação no caminho.
        # Foi o que aconteceu com o `06` ao subir para o Kaggle: o arquivo no repositório
        # estava correto (UTF-8 válido, sem BOM, sem mojibake) e chegou lá quebrado. Um
        # arquivo sem byte acima de 0x7F não tem como ser mal decodificado. Custa +5% de
        # tamanho, e estes arquivos são gerados — ninguém lê o diff deles.
        novo = json.dumps(nb, ensure_ascii=True, indent=1)

        if check:
            if not os.path.exists(caminho):
                divergentes.append(f"{spec['arquivo']} não existe")
                continue
            with open(caminho, encoding="utf-8") as f:
                atual = json.load(f)
            a = atual.get("metadata", {}).get("snake_arena", {}).get("assinatura")
            b = nb["metadata"]["snake_arena"]["assinatura"]
            if a != b:
                divergentes.append(
                    f"{spec['arquivo']}: assinatura {a} != {b} — o pacote mudou; "
                    "rode `python tools/gerar_notebooks.py`")
            continue

        with open(caminho, "w", encoding="utf-8") as f:
            f.write(novo)
        print(f"  {caminho}  ({len(novo) / 1024:.0f} kB, assinatura "
              f"{nb['metadata']['snake_arena']['assinatura']})")
    return divergentes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true",
                   help="só verifica se os notebooks estão em dia com o pacote")
    p.add_argument("--destino", default="notebooks")
    args = p.parse_args(argv)

    divergentes = gerar(args.destino, check=args.check)
    if divergentes:
        for d in divergentes:
            print("DIVERGENTE:", d)
        raise SystemExit(1)
    if args.check:
        print("notebooks em dia com o pacote")


if __name__ == "__main__":
    main()
