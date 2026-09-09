# alphazero/sims32/seed2

| | |
|---|---|
| Algoritmo | `alphazero` |
| Variante | `sims32` |
| Semente | `2` |
| Rede | `resnet_small` · 180.464 parâmetros |
| Passos de ambiente | 5.000.192 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **81.91** de score médio · 68.0% de tabuleiros cheios · mediana 97 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **84.09** de score médio · 68.2% de tabuleiros cheios · mediana 97 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

## O que tem nesta pasta

```
curva.png  (58 KB)
episodio_s21.gif  (63 KB)
episodio_s42.gif  (233 KB)
episodio_s7.gif  (201 KB)
history.json  (87 KB)
modelos/
  best.keras  (825 KB)
  last.keras  (825 KB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/alphazero/sims32/seed2
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras`, e mais nada, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `f1e812f31407d2a2` |
| Commit | `desconhecido` |
| Gravado em | `2026-08-29T15:50:02` |
| Plataforma | `kaggle` |
| Sistema | `Linux-6.12.90+-x86_64-with-glibc2.35` |
| GPUs visíveis | `1` |
| Python | `3.12.13` |
| TensorFlow | `2.20.0` |
| Keras | `3.13.2` |
| NumPy | `2.0.2` |
| Tempo de parede | 417 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
