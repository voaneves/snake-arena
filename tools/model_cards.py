"""Escreve (ou atualiza) o `README.md` de cada pasta de execução em `runs/`.

O model card nasce sozinho a cada `Recorder.save()`, então toda execução **nova** já vem
com o dela. Este script existe para as que vieram antes: são dezenas de pastas gravadas
quando `runs/<algo>/<variante>/seed<N>/` ainda era só `history.json` mais os pesos, e
nenhuma delas se explica para quem a recebe.

    python tools/model_cards.py                 # escreve o que falta
    python tools/model_cards.py --forcar        # reescreve todos
    python tools/model_cards.py --conferir      # não escreve nada; só lista o que falta

`--conferir` é o modo para CI: ele sai com código 1 se alguma pasta estiver sem cartão ou
com um cartão desatualizado, que é a forma de trancar a regra "toda execução publicada se
descreve" sem depender de ninguém lembrar de rodar isto.

Os pesos (`modelos/*.keras`) ficam fora do git. Num clone sem eles o cartão não dá para ser
refeito sem perder a descrição dos pesos: pasta sem pesos e com cartão nunca é
reescrita, e a conferência ignora as seções que listam arquivos; `--forcar` reescreve mesmo assim.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from snakeai.record import load, model_card                      # noqa: E402


def pastas(raiz):
    for base, _, arquivos in os.walk(raiz):
        if "history.json" in arquivos:
            yield base


def _sem_disco(cartao):
    """O cartão sem as duas seções que dependem de quais arquivos estão no disco."""
    return re.sub(r"(?ms)^## (O que tem nesta pasta|Como continuar o treino daqui)$.*?(?=^## |\Z)",
                  "", cartao)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("raiz", nargs="?", default=os.path.join(RAIZ, "runs"))
    p.add_argument("--forcar", action="store_true",
                   help="reescreve mesmo quando o conteúdo não mudou")
    p.add_argument("--conferir", action="store_true",
                   help="não escreve; sai com 1 se algum cartão faltar ou estiver velho")
    a = p.parse_args(argv)

    escritos, iguais, faltando, quebrados, sem_pesos = [], [], [], [], []
    for pasta in sorted(pastas(a.raiz)):
        rel = os.path.relpath(pasta, RAIZ)
        destino = os.path.join(pasta, "README.md")
        sem = (not a.forcar and os.path.exists(destino)
               and not glob.glob(os.path.join(glob.escape(pasta), "modelos", "*.keras")))
        try:
            texto = model_card(load(os.path.join(pasta, "history.json")), pasta)
        except Exception as e:                                   # noqa: BLE001
            quebrados.append((rel, f"{type(e).__name__}: {e}"))
            continue
        atual = None
        if os.path.exists(destino):
            with open(destino, encoding="utf-8") as f:
                atual = f.read()
        if sem:
            # Sem os pesos, confere o resto do cartão, mas nunca o reescreve.
            if _sem_disco(atual) != _sem_disco(texto):
                if a.conferir:
                    faltando.append(rel + "  (desatualizado)")
                else:
                    sem_pesos.append(rel + "  (desatualizado: refaça onde estão os pesos)")
            else:
                sem_pesos.append(rel)
            continue
        if atual == texto and not a.forcar:
            iguais.append(rel)
            continue
        if a.conferir:
            faltando.append(rel + ("" if atual is None else "  (desatualizado)"))
            continue
        with open(destino, "w", encoding="utf-8") as f:
            f.write(texto)
        escritos.append(rel)

    for rel, erro in quebrados:
        print(f"[erro] {rel}: {erro}")
    if a.conferir:
        for rel in faltando:
            print(f"[falta] {rel}")
        print(f"\n{len(iguais)} em dia, {len(faltando)} a escrever, "
              f"{len(quebrados)} com erro, {len(sem_pesos)} sem pesos (conferidos em parte)")
        return 1 if (faltando or quebrados) else 0
    for rel in escritos:
        print(f"[ok] {rel}/README.md")
    for rel in sem_pesos:
        if rel.endswith(")"):
            print(f"[aviso] {rel}")
    print(f"\n{len(escritos)} escritos, {len(iguais)} já em dia, "
          f"{len(quebrados)} com erro, {len(sem_pesos)} sem pesos (mantidos)")
    return 1 if quebrados else 0


if __name__ == "__main__":
    raise SystemExit(main())
