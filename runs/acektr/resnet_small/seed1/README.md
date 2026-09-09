# acektr/resnet_small/seed1

| | |
|---|---|
| Algoritmo | `acektr` |
| Variante | `resnet_small` |
| Semente | `1` |
| Rede | `resnet_small` · 180.464 parâmetros |
| Passos de ambiente | 5.005.312 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **80.02** de score médio · 49.8% de tabuleiros cheios · mediana 96 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **80.38** de score médio · 33.9% de tabuleiros cheios · mediana 92 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

## O que tem nesta pasta

```
curva.png  (71 KB)
episodio_s21.gif  (286 KB)
episodio_s42.gif  (292 KB)
episodio_s7.gif  (162 KB)
history.json  (113 KB)
modelos/
  best.keras  (825 KB)
  last.keras  (825 KB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/acektr/resnet_small/seed1
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras`, e mais nada, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `849d16d28efc2d5d` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-03T14:01:48` |
| Plataforma | `local` |
| Sistema | `Linux-6.1.176-223.369.amzn2023.x86_64-x86_64-with-glibc2.39` |
| GPUs visíveis | `1` |
| Python | `3.12.3` |
| TensorFlow | `2.21.0` |
| Keras | `3.15.1` |
| NumPy | `2.1.3` |
| Tempo de parede | 18 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
