# meme/nfnet_small/seed1

| | |
|---|---|
| Algoritmo | `meme` |
| Variante | `nfnet_small` |
| Semente | `1` |
| Rede | `nfnet_small` · 1.215.099 parâmetros |
| Passos de ambiente | 5.002.240 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **12.93** de score médio · 0.0% de tabuleiros cheios · mediana 12 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **13.69** de score médio · 0.0% de tabuleiros cheios · mediana 14 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

> **Fora da arena, por declaração.** rodada com o erro de unidade do `Replay Ratio` (docs/MEME.md §8.4): a conta de `train_steps` media a razao em transicoes e nao em sequencias, e como as janelas se sobrepoem 2x (trace_length 160, replay_period 80) o `Replay Ratio = 6,0` da Tabela 2 virou **SPI 3** — o braco que a Figura 15 do paper usa como o ruim. Sao 2.904 passos de gradiente contra os ~5.860 da versao corrigida. Mantida como registro do 'antes' e como base da autopsia do §8; o braco oficial do MEME sai de uma execucao nova com o pacote corrigido, no mesmo endereco.

## O que tem nesta pasta

```
curva.png  (71 KB)
episodio_s21.gif  (169 KB)
episodio_s42.gif  (75 KB)
episodio_s7.gif  (155 KB)
history.json  (139 KB)
modelos/
  best.keras  (4.9 MB)
  best.npz  (13.5 MB)
  last.keras  (4.9 MB)
  last.npz  (13.5 MB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/meme/nfnet_small/seed1
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras` e os `.npz` — o agente inteiro, redes auxiliares incluídas, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `36a5009cf099efc5` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-07T14:53:21` |
| Plataforma | `local` |
| Sistema | `Linux-6.1.176-223.369.amzn2023.x86_64-x86_64-with-glibc2.39` |
| GPUs visíveis | `1` |
| Python | `3.12.3` |
| TensorFlow | `2.21.0` |
| Keras | `3.15.1` |
| NumPy | `2.1.3` |
| Tempo de parede | 64 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
