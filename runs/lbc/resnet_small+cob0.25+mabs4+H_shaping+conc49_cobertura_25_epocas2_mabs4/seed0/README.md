# lbc/resnet_small+cob0.25+mabs4+H_shaping+conc49_cobertura_25_epocas2_mabs4/seed0

| | |
|---|---|
| Algoritmo | `lbc` |
| Variante | `resnet_small+cob0.25+mabs4+H_shaping+conc49_cobertura_25_epocas2_mabs4` |
| Semente | `0` |
| Rede | `resnet_small` · 286.896 parâmetros |
| Passos de ambiente | 5.013.504 de 5.000.000 |

## O número

* **`last`** — o oficial, a rede do último passo — **46.16** de score médio · 0.0% de tabuleiros cheios · mediana 52 · 1000 episódios
* **`best`** — o melhor checkpoint da curva — **47.32** de score médio · 0.0% de tabuleiros cheios · mediana 53 · 1000 episódios

Protocolo: 1000 episódios, semente 123, greedy, tabuleiro 10×10, sem filtro de segurança. O máximo possível no tabuleiro é 97.

## O que tem nesta pasta

```
curva.png  (71 KB)
episodio_s21.gif  (137 KB)
episodio_s42.gif  (318 KB)
episodio_s7.gif  (216 KB)
history.json  (159 KB)
modelos/
  best.json  (246 KB)
  best.keras  (1.3 MB)
  best.npz  (2.2 MB)
  last.json  (259 KB)
  last.keras  (1.3 MB)
  last.npz  (2.2 MB)
```

## Como conferir o número

Da raiz do repositório, com esta pasta no lugar:

```bash
python tools/reavaliar.py runs/lbc/resnet_small+cob0.25+mabs4+H_shaping+conc49_cobertura_25_epocas2_mabs4/seed0
```

O script reconstrói o agente a partir do `config` gravado aqui, carrega `modelos/last.keras` e roda o mesmo protocolo. Ele **não** exige igualdade exata quando a máquina é outra: a ordem de soma dos kernels muda os logits na quinta casa, o `argmax` de um passo apertado vira e o episódio inteiro segue outro caminho. Nesse caso o veredito é uma banda de 2·σ/√n — e ele diz qual dos dois regimes está usando.

## Como continuar o treino daqui

`semear_de_execucao` e `retomar` moram em `snakeai.plataforma` e `snakeai.agents.base`:

```python
semear_de_execucao('runs/lbc/resnet_small+cob0.25+mabs4+H_shaping+conc49_cobertura_25_epocas2_mabs4/seed0', cfg.ckpt_dir)
agente.retomar('last')
```

Voltam o passo global, a curva, o estado próprio do agente e **o estado dos otimizadores** — os momentos do Adam e companhia, que é o que separa "salvar para inferência" de "salvar para retomar". O que **não** volta:

* o **buffer de replay** (ou o rollout em curso). Quem retomar recomeça a coletar com a rede treinada — os primeiros milhares de passos saem de uma amostra mais pobre que a original.
* os fatores K-FAC de cada política da população.

## Procedência

| | |
|---|---|
| Assinatura do pacote | `a358deb3992f4c1b` |
| Commit | `desconhecido` |
| Gravado em | `2026-09-08T16:37:25` |
| Plataforma | `kaggle` |
| Sistema | `Linux-6.12.90+-x86_64-with-glibc2.35` |
| GPUs visíveis | `1` |
| Python | `3.12.13` |
| TensorFlow | `2.20.0` |
| Keras | `3.13.2` |
| NumPy | `2.0.2` |
| Tempo de parede | 30 min |

A `assinatura_pacote` é o SHA-256 do fonte do pacote embutido no notebook. É ela — e não o `commit`, que sai `desconhecido` no Kaggle e no Colab, onde quase todas estas execuções nascem — que diz qual código produziu este número.

As versões e as GPUs não são enfeite: elas são a condição para a reprodução **bit a bit**. Noutra máquina o número se reproduz dentro da banda, não na casa decimal.

*Gerado por `snakeai.record.model_card`. Editar aqui não muda nada: o arquivo é reescrito a cada gravação do registro.*
