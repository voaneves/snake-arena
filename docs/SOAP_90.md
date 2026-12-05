# Atrás dos 90 sem busca

Partida: `soap/resnet_small`, mediana **85,55** (sementes 85,12 / 85,55 / 86,01). Alvo:
**mediana ≥ 90** nas três sementes, no contrato (5 M passos, 1.000 episódios, último passo,
sem busca nem filtro).

## O que os registros já gravados mostram

**As opções do campeão colapsaram, nas três sementes.** Três dos quatro sintomas da §3 de
[`SOAP.md`](SOAP.md): `opcao_divergencia` nunca passa de 0,0051 (saudável: acima de ~0,1),
`opcao_uso_entropia` fica em 1,386 = `log 4` o treino inteiro (uso médio uniforme) e
`goa_amplitude` termina entre 0,003 e 0,006. O quarto não acompanha (`opcao_persistencia`
termina em 0,50–0,60, acima de 1/Z = 0,25). Pela divergência, as quatro sub-políticas fazem
a mesma coisa.
A vantagem de 4 pontos sobre o PPO **não pode ser atribuída a memória de opções**. Sobram as
diferenças de implementação: sem `vf_clip`, vantagem normalizada sobre o lote inteiro e
cabeças maiores. Qual delas pesa não foi medido.

**O fim do treino oscila.** As três sementes passam por avaliações de 89,3, 88,5 e 89,2
(semente 0 perto de 4,0 M passos, 1 e 2 perto de 4,5 M) e terminam entre 85,1 e 86,0. Com 1.000 episódios e desvio ~24,
o erro padrão é ~0,75: saltos de 5 a 8 pontos entre avaliações vizinhas são a política
mudando, não ruído de medição.

**Quase toda derrota é colisão.** Fome: 0,2% a 1,7% dos episódios. Colisão: 25% a 29%.

## Braços

Todos partem do SOAP padrão. Braços 1 e 3: commit `1575b63`, sem mudança no pacote. O
braço 2 usa o termo de espelho acrescentado depois dele
(o `meta.commit` dessas execuções também diz `1575b63`, porque rodam sobre o clone com os
arquivos do termo copiados por cima; o `snakeai/agents/soap.py` usado tem SHA-256 começando
em `d6071bc73d5af3fb`, com fim de linha LF).

| braço | variante | o que muda |
|---|---|---|
| 1 | `resnet_small_lr0_ent0` | `lr_end` 5e-5 → 0 e `ent_coef_end` 0,002 → 0 |
| 2 | `resnet_small+esp0.1_lr0_ent0` | o braço 1 e `espelho_coef` = 0,1 sobre 1/4 de cada minilote |
| 3 | `resnet_small_lr0_ent0_r16` | o braço 1 e `rollout` 32 → 16 |
| controle | `resnet_small_cpu` | SOAP padrão, sem mudança, na mesma máquina |

O braço 3 dobra as atualizações, mas também corta o minilote de 512 para 256 e encurta o
horizonte do GAE: um ganho não isola o número de atualizações.

### O espelho

A observação já é egocêntrica, então das oito simetrias do tabuleiro sobra o espelho
esquerda↔direita (ações 0↔2), uma simetria exata do jogo que nada no repositório explorava.
O termo segue o DrAC (Raileanu et al., 2020, [arXiv:2006.13649](https://arxiv.org/abs/2006.13649)):
`KL(π(·|s) ‖ π(·|espelho(s)))` mais o erro quadrático do crítico, com o lado original sem
gradiente. O dado espelhado não entra na razão do PPO. Coeficiente 0,1, o padrão do paper.

Limites: a consistência é cobrada opção a opção (com as opções colapsadas isso não pesa, mas
impediria opções quirais) e `π_ψ` não é regularizada, então o termo não garante que a
política com memória seja equivariante.

## Previsão, registrada antes de rodar (2026-12-04)

* **Braço 1.** A mediana das três sementes fica em **88 ou mais**: a deriva no fim explica
  parte da diferença até 90. **Falha** se a mediana for 86,0 ou menos (a melhor semente do
  SOAP padrão). Entre 86 e 88 não se distingue.
* **Braço 2** (espelho). A mediana supera a do braço 1. **Falha** se ficar igual ou abaixo.
* **Braço 3** (`rollout` 16). Idem, contra o braço 1.
* **Alvo.** Mediana ≥ 90 em qualquer braço.
* **Controle em CPU**, o último da fila. É o que separa o efeito do braço do efeito da
  máquina: a leitura final dos braços é contra ele, além dos limiares acima.

## Diferenças declaradas

* Estas execuções rodam em **CPU** (Linux em Docker, i5-14500); as do SOAP padrão rodaram
  em GPU. Um ganho de 2 a 3 pontos não é atribuível só ao braço — uma semente de ACKTR já
  diferiu em 19 pontos entre máquinas.
* Avaliação a cada 500 k passos, não 250 k, para caber no orçamento de CPU. A avaliação
  final é a do contrato.

## Emenda de 2026-12-05, antes de qualquer resultado

**A rodada em CPU foi interrompida e não conclui nada.** Parou entre 1,65 M e 1,85 M dos 5 M
passos do braço 1, o primeiro da fila. A única avaliação, a 1,5 M, deu 75,61 / 76,86 / 66,08
(sementes 0 / 1 / 2). Os checkpoints não são retomados em GPU: misturaria duas máquinas na
mesma execução.

A fila passa a rodar em GPU, do zero. Mudanças em relação ao que está acima:

* avaliação a cada 250 k passos, o padrão;
* o termo de espelho já está no commit `0836fb9`: não há mais clone remendado, e o
  `meta.commit` identifica o código;
* o controle passa a se chamar `resnet_small_controle` e roda logo depois do braço 1;
* **braço 4**, `resnet_small+esp0.1_lr0_ent0_r16` (braços 2 e 3 juntos). Previsão: mediana
  acima da do melhor entre os braços 2 e 3. **Falha** se ficar igual ou abaixo.

O que continua valendo: os limiares, o alvo e a leitura contra o controle. A máquina ainda
não é a das execuções originais do SOAP.

### O que se mediu antes de rodar: a política tem lado

Nos pesos publicados do PPO (release `v0.1.0-alpha`), sem treino, no protocolo oficial, em CPU
(`tools/avalia_espelho.py`):

| semente | original | só espelhada | média das duas |
|---|---|---|---|
| 0 | 81,50 | 81,50 | 47,34 |
| 1 | 78,87 | não medida | 44,80 |

A política espelhada pontua igual à original na semente 0, então o espelho é uma simetria
exata. A média das probabilidades das duas derruba o score em ~34 pontos, e a taxa de
tabuleiro cheio cai de ~60% para ~3%. A leitura mais provável, não testada, é que a política
aprende a preencher o tabuleiro girando sempre para o mesmo lado, e a média mistura os dois
sentidos.

Isto é uma ressalva aos braços 2 e 4, escrita antes de qualquer resultado deles: o termo de
espelho cobra justamente essa consistência durante o treino. As previsões não mudam.

### Coluna extra: média dos pesos

Toda execução da fila mantém também uma média móvel exponencial dos pesos, com horizonte de
200 k passos (`ema_passos`), que não toca no treino. Ela ataca a oscilação do fim descrita
acima. Ao final é avaliada no mesmo protocolo e gravada em `meta.ema`, como coluna à parte:
o número oficial continua sendo o do último passo. **Previsão (2026-12-05):** na mediana
das três sementes do braço 1, a média dos pesos supera o último passo em 1 ponto ou mais.
**Falha** se não superar por esse tanto.

## Como rodar (Colab ou Kaggle, com GPU)

São 15 execuções (5 braços × 3 sementes). O SOAP padrão levou ~22 min por semente na GPU em
que foi medido; numa T4 conte com 30 a 60 min cada, de 8 a 15 h ao todo. Numa célula:

```python
from google.colab import drive; drive.mount("/content/drive")             # só no Colab
!git clone --branch soap90 https://github.com/voaneves/snake-arena /content/snake-arena   # Kaggle: /kaggle/working/snake-arena
!mkdir -p /content/drive/MyDrive/lab90                                    # Kaggle: /kaggle/working/lab90
!cp /content/snake-arena/tools/fila_soap90.json /content/drive/MyDrive/lab90/fila.json
!for s in 0 1 2; do python -u /content/snake-arena/tools/treina_braco.py /content/drive/MyDrive/lab90 $s --sai; done
```

A tag `soap90` fixa o código: uma sessão retomada dias depois não pode pegar um `main`
diferente no meio da execução.
Se a sessão cair, rode a mesma célula (sem o `git clone` se a pasta ainda existir): o que
terminou fica marcado em `feitos/` e o resto retoma do checkpoint. No Kaggle, para continuar
noutra sessão é preciso copiar a pasta `lab90` da saída anterior para `/kaggle/working`
antes. Ao fim, procure `FALHOU` na saída e traga `lab90/runs/`.

## Resultado

Pendente.
