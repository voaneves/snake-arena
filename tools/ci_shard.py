"""Imprime os arquivos de teste da fatia `i` de `n`, equilibrados pela duração medida.

    pytest -q $(python tools/ci_shard.py 1 6)

Arquivos inteiros, o mais pesado primeiro na fatia mais leve. Os pesos (segundos) ficam em
`tests/shard_weights.json`; arquivo novo, ainda sem peso, entra com o peso mediano.
"""

from __future__ import annotations

import json
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parent.parent


def fatias(arquivos, pesos, n):
    padrao = sorted(pesos.values())[len(pesos) // 2] if pesos else 1
    saida = [[0, []] for _ in range(n)]
    for nome in sorted(arquivos, key=lambda a: (-pesos.get(a, padrao), a)):
        leve = min(saida, key=lambda f: f[0])
        leve[0] += pesos.get(nome, padrao)
        leve[1].append(nome)
    return [f[1] for f in saida]


def main(argv):
    i, n = int(argv[0]), int(argv[1])
    if not 1 <= i <= n:
        raise SystemExit("uso: ci_shard.py <fatia 1..n> <n>")
    pesos = json.loads((RAIZ / "tests" / "shard_weights.json").read_text(encoding="utf-8"))
    arquivos = [p.name for p in (RAIZ / "tests").glob("test_*.py")]
    escolhidos = fatias(arquivos, pesos, n)[i - 1]
    if not escolhidos:
        raise SystemExit("fatia vazia: o pytest rodaria a suíte inteira")
    print(" ".join("tests/" + a for a in escolhidos))


if __name__ == "__main__":
    main(sys.argv[1:])
