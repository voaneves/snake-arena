#!/usr/bin/env python3
"""Reavalia pesos já treinados com e sem a média de espelho, no mesmo protocolo e máquina.

    python tools/avalia_espelho.py <raiz dos pesos> <saida.json> <algo/variante/seedN> ...

`<raiz dos pesos>` é o `runs/` extraído do `modelos-*.zip` da release. Sem treino.
"""
import json
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras  # noqa: E402

import snakeai.nets  # noqa: E402,F401  (registra as camadas próprias)
from snakeai.eval import (evaluate, keras_policy, politica_conjugada,  # noqa: E402
                          politica_espelhada)


def main(raiz, saida, execucoes):
    # só as redes sem estado com saída (B, A); SOAP, LBC e os de valor ficam de fora
    outros = [e for e in execucoes if e.split("/")[0] not in ("ppo", "a2c", "acktr", "acer")]
    if outros:
        sys.exit(f"avalia_espelho não suporta: {', '.join(outros)}")
    res = {}
    for ex in execucoes:
        base = keras_policy(keras.models.load_model(
            os.path.join(raiz, ex, "modelos", "last.keras"), compile=False))
        res[ex] = {}
        for nome, pol in (("sem", base), ("conjugada", politica_conjugada(base)),
                          ("media", politica_espelhada(base))):
            st, _ = evaluate(pol)  # os padrões são os do contrato
            res[ex][nome] = st
            print(ex, nome, round(st["score_mean"], 2), "vit", round(st["win_rate"], 3),
                  flush=True)
        with open(saida, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
