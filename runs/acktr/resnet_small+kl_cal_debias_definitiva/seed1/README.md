# acktr/resnet_small+kl_cal_debias_definitiva/seed1

| | |
|---|---|
| Algoritmo | `acktr` |
| Variante | `resnet_small+kl_cal_debias_definitiva` |
| Semente | `1` |
| Rede | `resnet_small` · 180.464 parâmetros |
| Passos de ambiente | 5.005.312 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **79.03** de score médio · 71.4% de tabuleiros cheios · mediana 97 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **90.90** de score médio · 67.6% de tabuleiros cheios · mediana 97 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

## O que tem nesta pasta

```
curva.png  (69 KB)
episodio_s21.gif  (138 KB)
episodio_s42.gif  (275 KB)
episodio_s7.gif  (19 KB)
history.json  (110 KB)
export/
  best/
    modelo.keras  (824 KB)
    modelo_fp16.tflite  (394 KB)
    modelo_int8.tflite  (224 KB)
  last/
    modelo.keras  (825 KB)
    modelo_fp16.tflite  (394 KB)
    modelo_int8.tflite  (224 KB)
modelos/
  best.keras  (825 KB)
  last.keras  (825 KB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/acktr/resnet_small+kl_cal_debias_definitiva/seed1
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras`, e mais nada, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `a8ed01298eb66b12` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-03T16:27:07` |
| Plataforma | `local` |
| Sistema | `Linux-6.1.176-223.369.amzn2023.x86_64-x86_64-with-glibc2.39` |
| GPUs visíveis | `1` |
| Python | `3.12.3` |
| TensorFlow | `2.21.0` |
| Keras | `3.15.1` |
| NumPy | `2.1.3` |
| Tempo de parede | 16 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
