#!/usr/bin/env python3
"""Fila de treinos longos: uma semente por processo, braços lidos de um arquivo.

Cada linha de `<lab>/fila.json` é um braço:
``{"nome": ..., "codigo": ..., "algo": "soap", "config": {...}}``. O processo da semente
`N` treina, em ordem, os braços que ainda não têm marca de conclusão, e relê a fila entre
um braço e outro — dá para acrescentar trabalho sem derrubar o que está rodando.

Cada braço roda num subprocesso, com o pacote do diretório `codigo`. Apontando para um
clone à parte, editar a cópia de trabalho não muda um treino em curso; o `meta.commit` sai
de verdade. Um treino interrompido é retomado do checkpoint.

    python tools/treina_braco.py <lab> <semente> [--sai]

Sem `codigo`, o braço usa o próprio repositório deste script. `--sai` encerra quando a fila
acaba (Colab e Kaggle, onde ficar esperando só queima a cota), com código 1 se algo falhou.
"""
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def treina(lab, semente, braco):
    codigo = os.path.join(lab, braco.get("codigo", REPO))
    sys.path.insert(0, codigo)
    os.chdir(codigo)  # `meta.commit` vem do git daqui
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")

    from snakeai.agents import PPO, SOAP, PPOConfig, SOAPConfig

    agente_cls, config_cls = {"ppo": (PPO, PPOConfig),
                              "soap": (SOAP, SOAPConfig)}[braco["algo"]]
    # Um `ckpt_dir` por execução: o nome do checkpoint não tem semente nem variante.
    cfg = config_cls(seed=semente,
                     ckpt_dir=os.path.join(lab, "ckpt", f"{braco['nome']}_s{semente}"),
                     runs_dir=os.path.join(lab, "runs"),
                     **braco["config"])
    agente = agente_cls(cfg)
    print(f"braço={braco['nome']} semente={semente} variante={agente.variant}", flush=True)
    agente.retomar()
    agente.train()


def principal(lab, semente, sai=False):
    feitos = os.path.join(lab, "feitos")
    os.makedirs(feitos, exist_ok=True)
    falhas = {}
    while True:
        with open(os.path.join(lab, "fila.json"), encoding="utf-8") as f:
            fila = json.load(f)
        pendentes = [
            b for b in fila
            if not os.path.exists(os.path.join(feitos, f"{b['nome']}_s{semente}"))
            and falhas.get(b["nome"], 0) < 2
        ]
        if not pendentes:
            if sai:
                return 1 if any(n >= 2 for n in falhas.values()) else 0
            time.sleep(600)  # a fila pode ganhar trabalho; sair faria o Docker religar em laço
            continue
        braco = pendentes[0]
        inicio = time.time()
        rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), lab,
                              str(semente), braco["nome"]])
        if rc == 0:
            with open(os.path.join(feitos, f"{braco['nome']}_s{semente}"), "w") as f:
                f.write(f"{time.time() - inicio:.0f}\n")
        else:
            falhas[braco["nome"]] = falhas.get(braco["nome"], 0) + 1
            print(f"FALHOU {braco['nome']} rc={rc}", flush=True)


if __name__ == "__main__":
    lab, semente = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    sai = "--sai" in sys.argv
    if len(sys.argv) > 3 and not sai:
        with open(os.path.join(lab, "fila.json"), encoding="utf-8") as f:
            treina(lab, semente, next(b for b in json.load(f) if b["nome"] == sys.argv[3]))
    else:
        sys.exit(principal(lab, semente, sai))
