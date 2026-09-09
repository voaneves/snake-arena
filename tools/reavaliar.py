"""Reconfere o número de uma execução gravada, a partir da pasta dela.

Por que isto existe
-------------------
Uma tabela de resultados só vale o que vale a possibilidade de alguém a conferir. Até aqui
o repositório tinha as três peças — os pesos em `modelos/`, a configuração e a procedência
no `history.json` — e **nenhum caminho** que fosse de uma para a outra. Quem quisesse
validar uma linha do `RESULTADOS.md` teria que reconstruir à mão o agente, adivinhar quais
campos do config importam, carregar `.keras` e `.npz` nos lugares certos e reimplementar o
protocolo. O `tools/coluna_busca.py` fazia exatamente isso, mas só para a coluna com busca.

Este script é o caminho genérico, e ele **não** confia em nada além da pasta:

    python tools/reavaliar.py runs/soap/resnet_small/seed0
    python tools/reavaliar.py runs/ppo/resnet_small/seed0 --modelo best
    python tools/reavaliar.py runs/lbc/resnet_small/seed0 --verdict

O que ele confere, além do score
--------------------------------
Antes de medir, compara a configuração gravada com a que o código de **hoje** aceita. Três
coisas podem ter mudado desde a execução, e as três mudam o número em silêncio:

* um campo que existia no config e sumiu do dataclass — o parâmetro deixou de existir;
* um campo novo, que a execução não conhecia e cujo padrão de hoje entra na conta;
* a contagem de parâmetros da rede, que denuncia mudança de arquitetura mesmo com o mesmo
  `net`.

Nada disso impede a medição: o script avisa e mede. É a `meta.assinatura_pacote` do
registro que diz qual código produziu o número original — ver `docs/PROCEDENCIA.md`.

Sobre esperar o mesmo número
----------------------------
O protocolo é determinístico por contrato — 1.000 episódios, semente 123, greedy — e por
muito tempo este script tratou "determinístico" como sinônimo de "reproduzível bit a bit".
**Não é**, e a diferença é a coisa mais importante que ele tem a dizer.

Determinismo aqui significa: *mesmo binário, mesmo hardware, mesmos pesos → mesmo número,
sempre*. O que ele **não** garante é que o número sobreviva à troca de máquina. A cadeia é
esta:

1. a mesma convolução em float32 soma na ordem que o kernel escolher, e a ordem no cuDNN
   de uma GPU não é a da BLAS de uma CPU. A diferença nos logits fica na casa de
   `1e-5`–`1e-4`;
2. a ação é um `argmax`. Quase sempre a margem é enorme — a mediana medida no SOAP é
   `5,3` — mas em ~0,1% dos passos ela é menor que `0,01`;
3. **uma** ação trocada muda o episódio inteiro dali para a frente. O jogo é caótico: a
   cobra vira para o outro lado e nunca mais reencontra a trajetória antiga.

Está medido, não suposto. Perturbar o log-marginal do SOAP em `±1e-6` não muda nada
(`84,4870`, 4.172 passos); perturbar em `±1e-4` já muda o score (`84,1200`) e o número de
passos (`4.026`). E a execução `soap/resnet_small/seed0`, gravada numa GPU e remedida numa
CPU com **as mesmas** versões de TF, Keras e a mesma `assinatura_pacote`, dá `84,4870`
contra `85,5500` gravados — `Δ 1,06`, ou 1,3 erro padrão da média da própria amostra. O
`best` da mesma pasta erra por `1,06` também.

Por isso o veredito é condicional ao ambiente:

* **mesmo ambiente numérico** (versões, plataforma e nº de GPUs iguais): a exigência é
  igualdade exata. Qualquer diferença é código, config ou pesos;
* **ambiente numérico diferente**: a exigência é estatística. O script imprime o que mudou
  e compara `Δ` com `k·σ/√n` — o erro padrão da média gravada, com `k = 2` por padrão
  (`--k`). Dentro da banda, o par (pesos, protocolo) está confirmado; fora dela, há algo
  errado que o hardware não explica;
* **agente que amostra** (DreamerV3): a banda vale sempre, mesma máquina ou não.

A moral, para quem for publicar: o número da tabela é reproduzível **na máquina em que foi
medido**. Quem quiser bit a bit precisa do `meta` do `history.json` — ele guarda versões,
plataforma e aceleradores exatamente para isto.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import fields

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import snakeai.agents as agentes                        # noqa: E402
from snakeai.eval import verdict, format_verdict        # noqa: E402
from snakeai.record import CONTRATO                     # noqa: E402

#: Agentes cuja política **amostra** — dois `evaluate` da mesma rede não dão o mesmo
#: número, e "não bateu exatamente" não é evidência de nada.
ESTOCASTICOS = {"dreamerv3"}

#: O que precisa ser igual para que a igualdade **bit a bit** seja uma exigência razoável.
#: `n_gpus` está aqui porque é o que separa cuDNN de BLAS, que é a origem prática de toda
#: divergência que este script já viu; `platform` porque a mesma versão de TF compilada
#: para outra microarquitetura usa outros kernels. `assinatura_pacote` fica de fora da
#: lista porque é conferida à parte, com mensagem própria — ela diz que o **código** mudou,
#: que é um problema de outra natureza.
NUMERICOS = ("tensorflow", "keras", "numpy", "python", "platform", "n_gpus")

#: Quantos erros padrão da média cabem no "bate, considerando que a máquina é outra".
#: Dois é a escolha usual e é folgada: a divergência medida entre GPU e CPU no SOAP ficou
#: em 1,3.
K_PADRAO = 2.0


def ambiente_agora():
    """O ambiente numérico **desta** execução do script, nos campos do `meta` gravado."""
    import platform as _plat                                      # noqa: PLC0415

    import numpy as _np                                           # noqa: PLC0415

    from snakeai.plataforma import resumo_plataforma              # noqa: PLC0415

    d = {"python": sys.version.split()[0], "platform": _plat.platform(),
         "numpy": _np.__version__}
    for mod in ("tensorflow", "keras"):
        try:
            d[mod] = __import__(mod).__version__
        except Exception:                                         # noqa: BLE001
            pass
    d.update(resumo_plataforma())
    return d


def assinatura_agora(algo):
    """A `assinatura_pacote` que o notebook de `algo` teria **hoje**, ou `None`.

    É o mesmo hash que o `history.json` guarda: o SHA-256 do fonte inlinado do pacote. Ele
    responde a pergunta que nenhuma versão de biblioteca responde — *o código mudou desde
    que este número foi medido?* — e é a única procedência disponível para as execuções
    nascidas no Kaggle e no Colab, onde não há clone git.

    Devolve `None` sem drama se o gerador não puder ser importado: o script tem que rodar
    numa cópia da pasta, sem `tools/` completo, que é o cenário de quem só quer conferir.
    """
    try:
        sys.path.insert(0, os.path.join(RAIZ, "tools"))
        import gerar_notebooks as gn                              # noqa: PLC0415

        for spec in gn.NOTEBOOKS:
            if getattr(spec.get("agente"), "algo", None) != algo:
                continue
            modulos = gn.NUCLEO + [m for m in spec["modulos"] if m not in gn.NUCLEO]
            return gn._hash(gn.fonte_combinada(modulos))
    except Exception:                                             # noqa: BLE001
        return None
    return None


def compara_ambiente(meta, algo, verbose=True):
    """`(mesmo_ambiente, difs)` — e imprime o que mudou desde a execução.

    `mesmo_ambiente` é o que decide se o veredito exige igualdade exata ou uma banda. Um
    campo ausente de um dos lados **não** conta como diferença: registros antigos não
    gravavam `n_gpus`, e tratar a ausência como divergência transformaria "não sei" em
    "mudou", que é pior que o silêncio.
    """
    agora = ambiente_agora()
    difs = [(c, meta.get(c), agora.get(c)) for c in NUMERICOS
            if meta.get(c) is not None and agora.get(c) is not None
            and meta[c] != agora[c]]
    if verbose and difs:
        print("[ambiente] a máquina de hoje não é a da execução:")
        for c, g, h in difs:
            print(f"           - {c}: {g!r} na execução, {h!r} agora")
        print("           A ordem de soma dos kernels muda, os logits mudam na 5ª casa e "
              "um `argmax` apertado basta para o episódio inteiro seguir outro caminho. "
              "O veredito abaixo usa banda estatística, não igualdade.")

    gravada = (meta or {}).get("assinatura_pacote")
    hoje = assinatura_agora(algo)
    if verbose and gravada and hoje and gravada != hoje:
        print(f"[código] a `assinatura_pacote` mudou: {gravada} na execução, {hoje} "
              "hoje. Isto **não** é diferença de máquina — o fonte do pacote é outro. "
              "Ver `docs/PROCEDENCIA.md`.")
    return (not difs), difs


def classe_e_config(algo):
    """`"alphazero" → (AlphaZero, AlphaZeroConfig)`, pelo nome que o registro guardou."""
    for nome in dir(agentes):
        obj = getattr(agentes, nome)
        if isinstance(obj, type) and getattr(obj, "algo", None) == algo:
            cfg = getattr(agentes, f"{nome}Config", None)
            if cfg is None:
                raise SystemExit(f"achei o agente {nome} mas não o {nome}Config")
            return obj, cfg
    raise SystemExit(
        f"nenhum agente com algo={algo!r} em `snakeai.agents`. Ou o registro é de uma "
        "versão anterior deste repositório, ou o agente não está exportado no "
        "`snakeai/agents/__init__.py`.")


def le_registro(pasta):
    caminho = os.path.join(pasta, "history.json")
    if not os.path.exists(caminho):
        raise SystemExit(f"{caminho} não existe — isto não é uma pasta de execução")
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def monta_config(Config, gravado, ckpt_dir, runs_dir, verbose=True):
    """O config da execução, com o que o dataclass de hoje aceita — e o que divergiu."""
    aceitos = {f.name for f in fields(Config)}
    sumiram = sorted(set(gravado) - aceitos)
    novos = sorted(aceitos - set(gravado))
    kw = {k: v for k, v in gravado.items() if k in aceitos}
    # tuplas viram listas no JSON; alguns campos são declarados como tupla
    for f in fields(Config):
        if isinstance(f.default, tuple) and isinstance(kw.get(f.name), list):
            kw[f.name] = tuple(kw[f.name])
    kw.update(ckpt_dir=ckpt_dir, runs_dir=runs_dir,
              salvar_gif=False, salvar_grafico=False)
    if verbose and (sumiram or novos):
        print("[config] a configuração gravada e a de hoje divergem:")
        for c in sumiram:
            print(f"          - `{c}` estava no registro e não existe mais")
        for c in novos:
            print(f"          + `{c}` é novo; entra com o padrão de hoje "
                  f"({getattr(Config, c, '?')!r})")
        print("         A medição continua. Quem diz qual código produziu o número "
              "original é `meta.assinatura_pacote` — ver `docs/PROCEDENCIA.md`.")
    return Config(**kw)


def carrega(ag, modelos, tag, verbose=True):
    """Põe os pesos de `modelos/<tag>.*` dentro do agente. Devolve como conseguiu.

    Dois caminhos, e o segundo não é um detalhe: as **56 execuções já gravadas** deste
    repositório têm `modelos/<tag>.keras` e nada mais. O estado do treino só passou a
    viajar na pasta depois; recusá-las seria fazer um validador que não valida nenhum dos
    resultados publicados.

    * **completo** — `retomar(de=...)`, quando o `.json` está lá. Traz junto o
      `global_step`, a curva e o estado próprio do agente. É o único caminho que também
      serve para *continuar* o treino;
    * **só os pesos** — `.keras` no `self.model` e `.npz` nas redes extras. Basta para
      medir, que é o que este script faz: o protocolo não olha para `global_step`.
    """
    import keras                                                  # noqa: PLC0415

    if ag.retomar(tag, verbose=verbose, de=modelos):
        return "completo"

    keras_path = os.path.join(modelos, f"{tag}.keras")
    if not os.path.exists(keras_path):
        raise SystemExit(
            f"{keras_path} não existe. Uma pasta de execução precisa de "
            f"`modelos/{tag}.keras` para qualquer coisa ser medida.")

    ag.aquecer(verbose=verbose)
    try:
        ag.model.load_weights(keras_path)
    except Exception:                                             # noqa: BLE001
        ag.model.set_weights(keras.models.load_model(keras_path).get_weights())
    npz = os.path.join(modelos, f"{tag}.npz")
    tinha_extras = ag._carregar_extra(tag, npz)
    ag.on_model_reloaded()

    if ag.modelos_extra() and not tinha_extras:
        print(f"[aviso] este agente guarda parte de si fora do `.keras` "
              f"({', '.join(ag.modelos_extra())}) e {npz} não existe. O que for medido "
              "sai com essas peças **sorteadas**, e não é o agente da curva.")
    elif verbose:
        print(f"[pesos] sem `{tag}.json` na pasta: carreguei só os pesos. Dá para medir; "
              "não dá para continuar o treino desta pasta.")
    return "pesos"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pasta", help="a pasta da execução (a que tem history.json e modelos/)")
    p.add_argument("--modelo", default="last", choices=("last", "best"),
                   help="`last` é o número oficial da arena; `best` é o melhor checkpoint")
    p.add_argument("--episodios", type=int, default=CONTRATO["eval_episodes"],
                   help=f"{CONTRATO['eval_episodes']} é o contrato")
    p.add_argument("--ambientes", type=int, default=250)
    p.add_argument("--k", type=float, default=K_PADRAO,
                   help="quantos erros padrão da média cabem no veredito quando a máquina "
                        f"é outra (padrão {K_PADRAO:g}); ver o topo do arquivo")
    p.add_argument("--verdict", action="store_true",
                   help="roda os três regimes (piso, política pura, com filtro) em vez do "
                        "número sozinho")
    p.add_argument("--json", action="store_true", help="saída legível por máquina")
    a = p.parse_args(argv)

    reg = le_registro(a.pasta)
    modelos = os.path.join(a.pasta, "modelos")
    Classe, Config = classe_e_config(reg["algo"])
    silencioso = a.json

    meta = reg.get("meta", {}) or {}
    if not silencioso:
        print(f"execução : {reg['algo']}/{reg.get('variant')}/seed{reg.get('seed')}")
        print(f"assinatura: {meta.get('assinatura_pacote', '—')} "
              f"| TF {meta.get('tensorflow', '?')} | Keras {meta.get('keras', '?')} "
              f"| {meta.get('n_gpus', '?')} GPU(s) | {meta.get('plataforma', '?')}")
    mesmo_ambiente, difs = compara_ambiente(meta, reg["algo"], verbose=not silencioso)

    # O `ckpt_dir` vai para um temporário, e não para dentro da pasta da execução. A pasta
    # `runs/<algo>/<variante>/seed<N>/` é o **registro** de um resultado: conferir um
    # número não pode deixar lixo nela, nem dar a impressão de que aquele diretório é parte
    # do artefato. Nada é escrito lá aqui — este script só lê.
    with tempfile.TemporaryDirectory(prefix="reavaliar_") as tmp:
        cfg = monta_config(Config, reg.get("config", {}), tmp, tmp,
                           verbose=not silencioso)
        try:
            ag = Classe(cfg, variant=reg.get("variant"))
        except TypeError:                               # agente sem `variant=`
            ag = Classe(cfg)

        caminho = carrega(ag, modelos, a.modelo, verbose=not silencioso)

        gravado_params = int(reg.get("params") or 0)
        agora_params = int(ag.model.count_params()) if ag.model is not None else 0
        if not silencioso and gravado_params and gravado_params != agora_params:
            print(f"[rede] o registro diz {gravado_params:,} parâmetros e este código "
                  f"constrói {agora_params:,} — a arquitetura mudou desde a execução")

        alvo = reg.get("final" if a.modelo == "last" else "melhor", {}) or {}
        esperado = alvo.get("score_mean")

        if a.verdict:
            res = verdict(ag.politica(), board_size=cfg.board_size, episodes=a.episodios,
                          num_envs=a.ambientes,
                          canal_fome=getattr(ag.env, "canal_fome", False))
            medido = next((l["score_mean"] for l in res if l["regime"].startswith("agente")),
                          None)
            if not silencioso:
                print()
                print(format_verdict(res))
        else:
            stats = ag.avaliar(episodes=a.episodios)
            medido = stats["score_mean"]
            if not silencioso:
                print()
                print(f"score medido agora : {medido:.4f}  "
                      f"({stats['episodes']} episódios, {stats['win_rate']:.1%} de tabuleiros "
                      f"cheios)")
        veredito = "sem número gravado para comparar"
        n_gravado = int(alvo.get("episodes") or 0)
        dp = alvo.get("score_std")
        # O erro padrão da **média gravada**: `σ/√n` da mesma amostra de 1.000 episódios. Não é
        # o desvio de repetir a medição na mesma máquina (esse é zero), é a escala em que a
        # média se move quando as trajetórias mudam — que é o que a troca de hardware faz.
        sem = (float(dp) / (n_gravado ** 0.5)) if (dp and n_gravado) else None
        banda = (a.k * sem) if sem is not None else None
        dentro = None
        if esperado is not None and n_gravado and n_gravado != a.episodios:
            # Comparar 200 episódios com os 1.000 do registro compara duas **amostras**, não
            # dois agentes: a diferença esperada é o erro padrão, não zero. É o engano mais
            # fácil de cometer com este script, então ele nem tenta o veredito.
            veredito = (f"medições de tamanhos diferentes: {a.episodios} episódios agora "
                        f"contra {n_gravado} gravados ({esperado:.4f}). Rode com "
                        f"`--episodios {n_gravado}` para comparar de verdade.")
        elif esperado is not None:
            d = abs(medido - esperado)
            exato = d < 1e-6
            dentro = bool(banda is not None and d <= banda)
            faixa = (f" A banda é {a.k:g}·σ/√n = {banda:.4f} (σ={float(dp):.4f}, "
                     f"n={n_gravado}).") if banda is not None else ""
            if exato and mesmo_ambiente and reg["algo"] not in ESTOCASTICOS:
                veredito = (f"**bate exatamente** com o registro ({esperado:.4f}), no mesmo "
                            "ambiente numérico. É o resultado mais forte que este script pode "
                            "dar.")
            elif exato:
                veredito = f"bate com o registro ({esperado:.4f}), exatamente."
            elif reg["algo"] in ESTOCASTICOS:
                veredito = (f"o registro diz {esperado:.4f}, a medição dá {medido:.4f} "
                            f"(Δ {d:.4f}). Este agente **amostra** na avaliação: bater "
                            f"exatamente não é esperado nem exigido.{faixa} "
                            + ("Δ está dentro da banda." if dentro else
                               "Δ está **fora** da banda — é mais do que amostragem explica."))
            elif mesmo_ambiente:
                veredito = (f"**não bate**: o registro diz {esperado:.4f}, a medição dá "
                            f"{medido:.4f} (Δ {d:.4f}). O ambiente numérico é o mesmo e o "
                            "protocolo é determinístico, então a diferença é código, config "
                            "ou pesos — não hardware nem amostragem.")
            elif dentro:
                veredito = (f"**confere, dentro da banda**: o registro diz {esperado:.4f}, a "
                            f"medição dá {medido:.4f} (Δ {d:.4f}).{faixa} A máquina é outra "
                            "(ver `[ambiente]` acima), e nesse caso a igualdade exata não é "
                            "exigível — os pesos e o protocolo estão confirmados.")
            else:
                veredito = (f"**não bate**: o registro diz {esperado:.4f}, a medição dá "
                            f"{medido:.4f} (Δ {d:.4f}).{faixa} A máquina é outra, mas Δ está "
                            "**fora** da banda: é grande demais para ser só ordem de soma. "
                            "Procure em código, config ou pesos.")
        if not silencioso:
            print(f"\n{veredito}")

        if a.json:
            print(json.dumps({
                "pasta": a.pasta, "algo": reg["algo"], "variant": reg.get("variant"),
                "seed": reg.get("seed"), "modelo": a.modelo,
                "assinatura_pacote": reg.get("meta", {}).get("assinatura_pacote"),
                "score_gravado": esperado, "score_medido": medido,
                "episodios": a.episodios, "estocastico": reg["algo"] in ESTOCASTICOS,
                "params_gravado": gravado_params or None, "params_agora": agora_params,
                "mesmo_ambiente": mesmo_ambiente,
                "ambiente_difs": [{"campo": c, "execucao": g, "agora": h} for c, g, h in difs],
                "sem": sem, "k": a.k, "banda": banda, "dentro_da_banda": dentro,
                "carregamento": caminho,
            }, ensure_ascii=False, indent=1))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
