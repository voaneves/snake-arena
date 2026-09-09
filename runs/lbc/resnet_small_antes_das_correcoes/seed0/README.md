# lbc/resnet_small_antes_das_correcoes/seed0

| | |
|---|---|
| Algoritmo | `lbc` |
| Variante | `resnet_small_antes_das_correcoes` |
| Semente | `0` |
| Rede | `resnet_small` · 286.896 parâmetros |
| Passos de ambiente | 5.013.504 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **0.57** de score médio · 0.0% de tabuleiros cheios · mediana 0 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **10.45** de score médio · 0.0% de tabuleiros cheios · mediana 10 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

> **Fora da arena, por declaração.** primeira execução do LBC, com os padrões anteriores às correções §2.6–§2.9 do docs/LBC.md: logits de comportamento sem padronização, sem região de confiança em volta do gradiente do IMPALA, coeficiente de entropia agendado e bandit decidindo sem evidência. A autópsia está na §2.10 — a softmax da política alvo saturou em 540 k passos (`ent` 5e-6, `entropia_comportamento` 6e-4, `razao_media` 1,0000) e a execução ficou 2,3 M de passos num ponto fixo absorvente, terminando em 0,57 ponto com 100% dos episódios encerrados por fome. Mantida como registro do 'antes'; o braço oficial do LBC sai de uma execução nova com o pacote corrigido.

## O que tem nesta pasta

```
curva.png  (77 KB)
episodio_s21.gif  (18 KB)
episodio_s42.gif  (18 KB)
episodio_s7.gif  (18 KB)
history.json  (107 KB)
modelos/
  best.keras  (1.3 MB)
  last.keras  (1.3 MB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/lbc/resnet_small_antes_das_correcoes/seed0
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

> **Esta pasta não retoma treino.** Ela tem os `.keras`, e mais nada, mas não o `modelos/last.json` com o passo global, a curva e o estado dos otimizadores: foi gravada antes de o estado do treino passar a viajar junto com o resultado. Dá para medir e para jogar; não dá para continuar de onde parou.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `3d2d21a62b187954` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-01T14:35:37` |
| Plataforma | `local` |
| Sistema | `Linux-6.1.176-223.369.amzn2023.x86_64-x86_64-with-glibc2.39` |
| GPUs visíveis | `1` |
| Python | `3.12.3` |
| TensorFlow | `2.21.0` |
| Keras | `3.15.1` |
| NumPy | `2.1.3` |
| Tempo de parede | 22 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
