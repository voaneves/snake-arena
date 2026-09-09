# lbc/resnet_small+H_shaping+conc100_bala_de_platina/seed0

| | |
|---|---|
| Algoritmo | `lbc` |
| Variante | `resnet_small+H_shaping+conc100_bala_de_platina` |
| Semente | `0` |
| Rede | `resnet_small` · 286.896 parâmetros |
| Passos de ambiente | 5.013.504 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **43.33** de score médio · 0.0% de tabuleiros cheios · mediana 48 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **45.25** de score médio · 0.0% de tabuleiros cheios · mediana 50 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

## O que tem nesta pasta

```
curva.png  (70 KB)
episodio_s21.gif  (255 KB)
episodio_s42.gif  (325 KB)
episodio_s7.gif  (190 KB)
history.json  (146 KB)
modelos/
  best.keras  (1.3 MB)
  last.keras  (1.3 MB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/lbc/resnet_small+H_shaping+conc100_bala_de_platina/seed0
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras`, e mais nada, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `1615dd4a2cdb216c` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-04T19:25:44` |
| Plataforma | `colab` |
| Sistema | `Linux-6.6.122+-x86_64-with-glibc2.35` |
| GPUs visíveis | `1` |
| Python | `3.13.15` |
| TensorFlow | `2.20.0` |
| Keras | `3.13.2` |
| NumPy | `2.1.3` |
| Tempo de parede | 37 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
