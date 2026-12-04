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

## Como rodar

Imagem (`Dockerfile`):

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir tensorflow-cpu==2.21.0 keras==3.15.1 numpy==2.1.3 matplotlib pillow pytest
RUN apt-get update -qq && apt-get install -y -qq git
```

```bash
docker build -t snake-lab .
git clone . checkpoints/lab90/base && git -C checkpoints/lab90/base checkout 1575b63
cp -r checkpoints/lab90/base checkpoints/lab90/esp   # e copiar por cima snakeai/agents/{soap,__init__}.py
cp tools/treina_braco.py checkpoints/lab90/
# checkpoints/lab90/fila.json lista os braços (e o clone de cada um); um contêiner por semente
docker run -d --name lab90_s0 --restart unless-stopped -e OMP_NUM_THREADS=6 -e KMP_BLOCKTIME=0   -v "$PWD/checkpoints/lab90:/lab" snake-lab bash -c   "git config --global --add safe.directory '*'; python -u /lab/treina_braco.py /lab 0 >> /lab/semente0.log 2>&1"
```

O processo não sai quando a fila acaba (fica esperando trabalho novo): pare com
`docker stop lab90_s0 lab90_s1 lab90_s2` quando `checkpoints/lab90/feitos/` estiver completo,
e procure `FALHOU` nos `semente*.log`.

## Resultado

Pendente.
