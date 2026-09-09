# O contrato de comparabilidade

Este é o documento que dá sentido ao repositório. **Nenhum resultado entra no gráfico da
arena se não obedecer ao que está aqui** — não por burocracia, mas porque um número
incomparável dentro de um gráfico comparativo parece legítimo, e isso é pior do que não
ter o número.

O contrato é código: `snakeai/record.py` o define como constante, `validate()` o aplica a
cada execução, e `tests/test_record.py` trava cada cláusula.

## As regras

| Item | Valor fixado | Onde vive |
|---|---|---|
| Ambiente | `VecSnake` | `CONTRATO["env"]` |
| Tabuleiro | 10 × 10 | `CONTRATO["board_size"]` |
| Fome | `starve_base = 100` passos desde a última comida | `CONTRATO["starve_base"]` |
| Observação | 5 canais egocêntricos `(B, B, 5)` | `CONTRATO["n_channels"]`, `["obs"]` |
| Ações | 3 relativas, com máscara de morte imediata | `CONTRATO["n_actions"]` |
| Recompensa | `+1` comer · `−1` morrer · `0` passo | `CONTRATO["reward_food"]`, `["reward_death"]` |
| **Métrica** | `score` = comida comida, começando em **0** | `CONTRATO["metric"]` |
| **Orçamento** | **5.000.000** passos de ambiente | `ORCAMENTO_OFICIAL` |
| Avaliação | 1.000 episódios, greedy, `seed=123`, **sem** filtro de segurança | `CONTRATO["eval_*"]` |
| Sementes | 3 por configuração (0, 1, 2) | convenção da arena |
| Piso | política aleatória **com máscara** = **1,21 ± 0,06** | medido |
| Teto | **97** — score perfeito num 10 × 10 | `SCORE_PERFEITO` |

## Por que cada regra existe

**Score, nunca comprimento.** O repositório antigo registrava `snake.length`, que começa em
3. Um "16" daquelas curvas é um score 13. Foi a primeira e mais silenciosa fonte de
incomparabilidade: dois números na mesma unidade aparente, medindo coisas diferentes.

**Passos de ambiente, não episódios.** Com centenas de ambientes em paralelo, "episódio"
deixa de ser unidade de tempo — e encolhe conforme o agente melhora: no começo são ~200
passos por episódio, com score ~50 já são ~700. Medir em episódios **premia quem morre
rápido**. O número de episódios vai junto no registro, para quem quiser a leitura antiga.

**O mesmo orçamento para todos.** Comparar um algoritmo que treinou 5 M passos com outro
que treinou 500 mil não mede algoritmo, mede paciência. Validado por execução e conferido
de novo no conjunto, quando a arena é montada.

**A amostra de avaliação não pode ser "os primeiros a terminar".** Episódios curtos
terminam primeiro; se a coleta parar ao atingir 1.000, eles dominam e **o agente é
subestimado** — quanto melhor o agente, maior o viés. Cada ambiente contribui com o mesmo
número de episódios. Foi essa correção que moveu o piso medido de 1,08 para 1,21.

**Greedy, sem exploração.** O número honesto é o da política, não o da política com sorte.
Por isso as noisy nets desligam o ruído em `training=False`: sem isso, o mesmo modelo daria
resultados diferentes a cada avaliação.

**O filtro de segurança fica de fora da curva.** O flood-fill é pós-processamento de
inferência, não política aprendida. Vale como coluna separada da tabela — e a mesma regra
se aplica ao **MCTS na hora de jogar**: busca é computação extra no momento da inferência,
então AlphaZero e MuZero são medidos na curva pela **rede pura**, e com busca numa coluna à
parte.

O DreamerV3 passa por essa regra sem asterisco, e vale dizer por quê: ele também tem modelo
do mundo, mas não o usa para agir. O modelo serve para **treinar** o ator em rollouts
imaginados; na hora de jogar, a rede olha o estado latente e escolhe. Não há computação de
inferência extra a descontar. O que ele tem de diferente é **memória**: a política é
recorrente, e por isso `evaluate` avisa a política de onde cada episódio terminou
(`apos_passo`). Sem esse aviso, o latente atravessaria a morte da cobra e o Dreamer seria
medido **para baixo** — um defeito de medição que pareceria um resultado.

**Três sementes.** Uma curva de RL de execução única não é resultado, é anedota. A arena
mostra a mediana com faixa interquartil.

## Uma regra que é de leitura, não de medição

**Oito é o limite de uma paleta categórica.** Com nove algoritmos, a nona cor seria
indistinguível de alguma das oito sob daltonismo — e uma cor ambígua num gráfico
comparativo é a mesma classe de erro que um eixo x fabricado: parece informação e não é.
`cores_por_algoritmo` **levanta exceção** no nono em vez de gerar matiz nova.

A saída é mudar a forma, não a paleta: `arena_figure` troca sozinha para *small multiples*,
um painel por família (política · valor · modelo do mundo), com as demais curvas em cinza na
mesma escala para que a comparação entre famílias não se perca. O painel do legado continua
com o eixo x próprio, em episódios.

## O último modelo e o melhor checkpoint

RL profundo **não melhora monotonicamente**. A garantia de melhora monotônica é da
*policy iteration* tabular e morre quando a tabela vira uma rede; no DQN é pior, porque
aproximação + bootstrapping + off-policy é a tríade sem prova de convergência nenhuma.
Medido aqui: na primeira execução longa do ACKTR, **8 das 21 avaliações** tinham um
checkpoint anterior melhor que o modelo daquele momento — numa delas, 21,7 pontos melhor.

Por isso cada execução guarda dois resultados:

| campo | o que é | onde aparece |
|---|---|---|
| `final` | o modelo do **último** passo | a curva e o **número oficial** da arena |
| `melhor` | o **melhor checkpoint**, com o passo em que apareceu | coluna à parte na tabela |
| `busca` | o agente medido com a **máquina que ele usa para jogar** | coluna à parte, nunca na curva |

O oficial é o `final`, e a razão é a mesma que mantém a busca do AlphaZero fora da curva:
escolher o melhor entre N avaliações **premia quem foi medido mais vezes**. Com avaliação
ruidosa, mais medições significa maior chance de uma sair alta por acaso, e aí a régua
passaria a depender de `eval_every_steps`. O `final` mede o que o algoritmo entrega,
instabilidade inclusa — e instabilidade é um resultado, não um detalhe a esconder.

O `melhor` fica registrado porque é a resposta de outra pergunta legítima: *qual modelo eu
levo para o jogo?* As duas convivem, rotuladas, em vez de uma virar a outra em silêncio.

Os dois `.keras` vão para `runs/<algo>/<variante>/seed<N>/modelos/`, junto com a curva e os
GIFs: a pasta de uma execução tem que ser autossuficiente. Um `history.json` que afirma um
score sem o modelo que o produziu é, num repositório feito para tornar resultados
comparáveis, exatamente o que não serve.

## Políticas com memória, e o que o protocolo exige delas

O contrato diz "1.000 episódios, greedy, `seed=123`". Para um agente sem estado interno isso
é tudo. Três agentes daqui **têm** estado interno — o DreamerV3 carrega o latente do modelo do
mundo, o SOAP carrega a crença sobre a opção corrente, o LBC carrega o comportamento sorteado
por episódio — e para eles a frase esconde uma segunda metade.

A política que `snakeai/eval.py` consome pode expor um método a mais:

```python
politica(obs, mask) -> logits          # obrigatório
politica.apos_passo(acoes, done)       # opcional; quem tem memória precisa
```

`apos_passo` recebe **o que de fato aconteceu**: a ação escolhida — que pode não ser o
argmax, se o filtro de segurança agiu — e onde o episódio terminou, para zerar o estado
interno ali. Sem a segunda metade, duas coisas quebram, e nenhuma levanta exceção:

* o estado interno **congela no valor inicial**, e o número publicado é de uma política mais
  fraca que a treinada. A conclusão "modelo do mundo não ajuda aqui" viria do defeito de
  medição, não do algoritmo;
* o estado **atravessa a morte da cobra** e leva a crença de uma partida para dentro da
  próxima.

Isto é regra de contrato e não detalhe de implementação, porque muda o número oficial. A
prova de que não é hipotético está na §3.6 da revisão: o renderizador de GIF **não** chamava
`apos_passo`, e todos os GIFs de DreamerV3 gerados até a correção mostram uma política que
nunca existiu.

Uma consequência que também é de contrato: **a exportação para TFLite não afirma paridade de
ação** para esses agentes. Um `.tflite` que recebe só a observação não consegue reproduzir
uma política cuja ação depende de estado interno; os arquivos continuam sendo gerados e
medidos, e o que não se afirma é a paridade.

E onde a paridade **é** afirmada, ela precisa ser uma medição de verdade. Até a §2.26 da
revisão não era: a conferência reduzia a saída da rede a "um escore por ação" só do lado
Keras, então quebrava no Rainbow — cuja saída é `(lote, ações, átomos)` — e, pior, entregava
número sem quebrar no LBC e no ACER, onde a saída de política do `.tflite` era escolhida por
uma heurística que casava o crítico. Os valores publicados eram 0,315 e 0,210, que é o acaso
com três ações. A regra que ficou: a mesma redução nos dois lados, a saída do `.tflite`
casada pela forma do tensor do Keras, e desempate pelo valor quando duas saídas têm a mesma
forma. Um relatório de exportação anterior a essa correção não sustenta a linha
`acoes_iguais` — os arquivos continuam válidos, a afirmação sobre eles não.

## O que cada agente tem além da rede pura, e como isso é reportado

A curva oficial mede **a política pura, greedy, sem nenhuma ajuda externa**. É o que torna
as curvas comparáveis. Mas os quatorze algoritmos não são iguais no que carregam na hora de
decidir, e fingir que são seria a mesma desonestidade em outra direção. O levantamento,
feito lendo o código e não a intuição:

| categoria | quem | como aparece |
|---|---|---|
| **busca na hora de agir** | `06_alphazero` (MCTS sobre o `VecSnake`), `07_muzero` (MCTS sobre a rede `g`) | **coluna separada.** `avaliar_com_busca` roda o protocolo oficial — 1.000 episódios, greedy sobre as contagens de visita, semente 123 — e o resultado vai para o campo `busca` do registro. Nunca entra na curva |
| **memória interna** | `09_dreamerv3` (`h`,`z` do RSSM), `11_soap` (crença de opção) | **já é a curva.** O latente *é* a política, não um acessório: não existe "rede pura" para separar, e medir sem ele seria medir um agente que não existe. O `evaluate()` sustenta isso pelo contrato `apos_passo` — ver a seção sobre políticas com memória |
| **filtro de flood-fill** | **todos** | terceira linha do `verdict()`, para o benchmark inteiro. É computação extra na hora de jogar, disponível a qualquer agente, e por isso já nasceu em coluna própria |
| nada além da rede | PPO, A2C, ACER, ACKTR, ACEKTR, DQN, Rainbow, LBC | a curva e ponto. O LBC parece exceção e não é: ele avalia **uma** política da população, que é rede pura |

O critério que separa a primeira linha da segunda é uma pergunta só: **o agente consegue
jogar sem aquilo?** O AlphaZero e o MuZero conseguem — a rede sozinha é um agente completo,
e a busca é computação empilhada por cima, com um botão (`num_simulations`) que troca tempo
por qualidade. Comparar esse botão ligado contra a política crua dos outros seria repetir,
com roupa nova, o erro que este repositório existe para consertar. O Dreamer e o SOAP não
conseguem, e aí não há coluna a separar.

Uma honestidade que fica registrada: isto **não** iguala FLOPs por decisão. O Dreamer gasta
~3 chamadas de rede por jogada (encoder → RSSM → ator) contra 1 do PPO, e o AlphaZero com
busca gasta 33. O contrato é sobre passos de ambiente e protocolo de avaliação, não sobre
computação de inferência — e a saída honesta, quando isso importar, é uma coluna
"avaliações de rede por jogada" na tabela de resultados, para todo mundo, em vez de mudar o
contrato.

## A capacidade **não** está igualada

O contrato iguala o orçamento de passos de ambiente. Ele não iguala o tamanho da rede — e
a variação entre os quatorze é de **21×**. Isso não é defeito: cada algoritmo precisa do que
precisa, e obrigar o DreamerV3 a caber no orçamento de parâmetros do PPO seria mutilar o
que ele é. O defeito seria não dizer. Até aqui o número só existia **depois** da execução,
na coluna `params` do `RESULTADOS.md`, então "o ACER tem quase o dobro do A2C?" custava 5 M
de passos para ser respondido.

A tabela sai dos mesmos construtores que os agentes chamam, na configuração padrão de cada
notebook — `python tools/tabela_parametros.py` a regera, e um teste falha se ela divergir:

| notebook | algoritmo | tronco | `model` | extras | total | × PPO |
|---|---|---|---:|---:|---:|---:|
| `01_ppo` | ppo | `resnet_small` | 180.464 | — | 180.464 | 1.00× |
| `02_dqn` | dqn | `resnet_small` | 333.475 | — | 333.475 | 1.85× |
| `03_rainbow` | rainbow | `resnet_small` | 1.196.648 | — | 1.196.648 | 6.63× |
| `04_a2c` | a2c | `resnet_small` | 180.464 | — | 180.464 | 1.00× |
| `05_acer` | acer | `resnet_small` | 334.878 | — | 334.878 | 1.86× |
| `06_alphazero` | alphazero | `resnet_small` | 180.464 | — | 180.464 | 1.00× |
| `07_muzero` | muzero | `resnet_small` | 154.608 | 118.485 | 273.093 | 1.51× |
| `08_acktr` | acktr | `resnet_small` | 180.464 | — | 180.464 | 1.00× |
| `09_dreamerv3` | dreamerv3 | `dreamer_small` | 198.403 | 3.530.887 | 3.729.290 | 20.67× |
| `10_lbc` | lbc | `resnet_small` | 286.896 | — | 286.896 | 1.59× |
| `11_soap` | soap | `resnet_small` | 300.036 | — | 300.036 | 1.66× |
| `12_acektr` | acektr | `resnet_small` | 180.464 | — | 180.464 | 1.00× |
| `13_meme` | meme | `nfnet_small` | 1.215.099 | 878.499 | 2.093.598 | 11.60× |
| `14_asingd` | asingd | `resnet_small` | 180.464 | — | 180.464 | 1.00× |

Como ler:

* **sete dos quatorze são a mesma rede**, 180.464 parâmetros de `build_actor_critic` sobre
  o `resnet_small`: PPO, A2C, ACKTR, ACEKTR, ASINGD e AlphaZero. Os três de segunda ordem
  entram aqui de propósito — ACKTR, ACEKTR e ASINGD só diferem no pré-condicionador, e
  medir a curvatura exige que o resto seja idêntico até o número de parâmetros. As comparações dentro desse grupo —
  que são as do §"as três perguntas" e as três ablações de orçamento — têm capacidade
  igualada por construção, e são as únicas que têm;
* **ACER, 1,86×**, e a diferença inteira está numa linha sem justificativa escrita.
  `build_policy_q` projeta o tronco com `Conv2D(8, 1)` antes de achatar, enquanto
  `build_actor_critic` usa `Conv2D(2, 1)`: 800 features entrando na `Dense(256)` em vez de
  200, ou 205.056 parâmetros contra 51.456. O que o algoritmo **de fato** exige — o crítico
  devolver `Q(s,·)` por ação em vez de um escalar, que é o que o Retrace consome — custa 771
  contra 257. A assimetria é do `8`, não do Retrace;
* **DQN 1,85× e Rainbow 6,63×** — a mesma projeção de 8 filtros, mais o que o Rainbow soma
  em cima: `dueling` duplica a corrente densa, `n_atoms=121` multiplica a saída por 121, e
  cada `NoisyDense` guarda μ **e** σ. A cabeça sozinha tem 1.069.000 parâmetros, oito vezes
  o tronco que a alimenta;
* **MuZero** é o único que fica **abaixo** do PPO no `.keras` (0,86×) e acima no total: o
  `model` é o composto `h`+`f`, e a dinâmica `g` — 118.485 parâmetros que a busca usa a cada
  simulação — mora fora dele;
* **DreamerV3, 20,7×**, é o modelo do mundo — e **metade dele é uma única camada**. O
  posterior sozinho tem 1.770.240 parâmetros, 47% do agente, porque recebe `[h, emb]` com
  `emb` de **6.400**: o encoder não reduz a resolução, então achatar o tabuleiro 10×10 com 64
  canais entrega 6.400 features a uma `Dense(256)`. O encoder que produz esse vetor tem
  20.064 parâmetros — a conta inteira está na camada que o **consome**, não na que o produz.
  Depois dele vêm decoder (421.925), GRU (394.752), cabeças de recompensa e continuação
  (264.192), crítico (263.167), máscara (198.403), ator (198.403) e prior (131.840). O ator,
  que é o que joga, está na mesma ordem do PPO; comparar o Dreamer pelo `.keras` do ator
  seria comparar a ponta do iceberg. A rede-alvo do crítico **não** entra: é cópia
  periódica, e contá-la contaria o crítico duas vezes — o alvo do DQN nunca entrou, e o
  critério é o mesmo nas quatorze linhas;
* **LBC 1,59× e SOAP 1,66×** carregam três políticas e quatro opções sobre um tronco
  **compartilhado**. O desvio está declarado em `LBC.md`: o paper trata cada política como
  um modelo independente, e três ResNets separadas triplicariam o custo por passo.
* **MEME, 11,6×**, e é o único que **não** roda o tronco do contrato no braço principal —
  `nfnet_small` é o `C1` do paper, e desligá-lo apagaria um dos sete consertos que ele mede.
  O braço `resnet_small` existe para ser o par comparável, e os dois troncos têm ~130k
  parâmetros: a diferença entre eles é de normalização, não de capacidade (`docs/MEME.md`
  §3).

  A conta é quase toda de **cabeça e núcleo**, não de tronco: três saídas — `Q_e`, `Q_i` e
  `π_dist` —, cada uma emitindo `16 políticas × 3 ações` com duas camadas ocultas antes
  (479k), mais a `LSTMCell` do Apêndice B.3 (443k) e o encoder com as features não-visuais
  do B.2 (293k). As 16 cabeças numa passada só são o que torna o treino de mistura cruzada
  barato. Os 878.499 de extras são o preditor do RND e a rede de predição de ação, que
  carregam a recompensa intrínseca — e, desde o B.2, também duas das features.

  O que **não** entra: a rede online e o alvo — `self.model` do MEME são os *pesos de
  avaliação*, a média móvel da online com `η_eval = 0,995`, e as três têm a mesma
  arquitetura; nem a rede aleatória do RND, que é congelada. O critério é o mesmo do alvo do
  Dreamer e do DQN.

A regra de leitura que sai disto: **quando duas curvas diferem e a capacidade também, o
efeito não está isolado** — o par mede algoritmo *mais* tamanho de rede, e a conclusão tem
de dizer isso. Os pares limpos são os seis de 180.464 entre si, e cada ablação contra o seu
próprio braço de controle, que por construção compartilha a rede.

## As três perguntas, separadas

O gráfico principal responde **uma** pergunta: *quem vai mais longe com os mesmos dados?*
Ele é o oficial, e é o padrão da literatura. Mas duas outras perguntas legítimas moram nos
mesmos dados, e juntá-las numa única resposta seria fingir que são a mesma coisa.

| pergunta | como se lê | onde está |
|---|---|---|
| quem vai mais longe com os mesmos dados | curva na **vertical**, num x fixo | gráfico e coluna `score médio (last)` |
| quem chega antes a um nível dado | curva na **horizontal**, num y fixo | coluna `passos até 40` |
| quem entrega mais por hora de GPU | outro eixo x | `arena_tempo`, painel separado |

**Passos até o limiar.** Sem interpolação: a resolução é a cadência de avaliação, e
interpolar inventaria precisão que a amostragem não tem. Sementes que não chegaram ficam
**fora** da mediana, com o `(k/n)` denunciando — incluí-las como um número grande
arbitrário seria pior que omitir.

**Horas de GPU.** O eixo oficial iguala os *dados vistos*; ele não iguala o *esforço*. Um
passo de AlphaZero é uma busca em árvore inteira, um de DQN é uma passada de rede — a mesma
posição no eixo x custa ordens de grandeza diferentes. Isso não é defeito do contrato, é o
que "passos de ambiente" significa; mas é meia verdade, e a outra metade agora está
desenhada.

Esse painel só vale **dentro do mesmo hardware**. Uma curva de P100 ao lado de uma de T4
compara aceleradores, não algoritmos, e nada no gráfico denunciaria — por isso o registro
guarda plataforma e GPU, e o painel escreve o aviso na figura quando elas divergem.

## Os melhores modelos nas suas melhores tentativas

Esta é a quarta pergunta, e ela tem uma resposta errada tentadora: **o máximo**. O maior
número que qualquer semente de qualquer algoritmo produziu em qualquer regime, tudo numa
lista só.

O problema não é filosófico, é aritmético: **o máximo cresce com o número de sorteios.**
Sob a hipótese nula de que dois algoritmos são idênticos, aquele que rodou três sementes
espera um máximo maior que o que rodou uma — não porque seja melhor, mas porque sorteou
mais vezes. O `alphazero/sims32` tem três sementes e o `muzero/unroll5` tem uma; comparar
os máximos dos dois é comparar 3 sorteios com 1, e a diferença que aparece é em parte a
resposta a uma pergunta que ninguém fez.

Então o painel `arena_melhores` desenha **três medianas entre sementes**, uma por regime.
O que varia entre as barras é a pergunta, não a estatística:

| barra | a pergunta | de onde sai |
|---|---|---|
| `final` | como o algoritmo **terminou** | `final.score_mean`, mediana entre sementes — é o número oficial |
| `melhor` | o melhor que ele **produziu** | `melhor.score_mean`, mesma agregação |
| `com busca` | o que você **levaria para jogar** | `busca_oficial`, mesma agregação |

### O viés que sobra, e que fica escrito na figura

A mediana entre sementes não conserta tudo. O `melhor` continua sendo um **máximo sobre os
~20 pontos de avaliação** de cada execução, então é otimista por construção. E o tamanho
disso não é uniforme entre algoritmos: com 1.000 episódios o erro padrão da média é
`desvio/√1000`, que vale ~0,25 para o AlphaZero (desvio 7,9) e ~0,88 para o MuZero (desvio
27,9). Sobre um platô de ~8 avaliações, `E[máx]` fica cerca de 2 desvios acima da média —
meio ponto para um, uns dois pontos para o outro.

**Quanto mais instável o algoritmo, mais o `melhor` o favorece.** Uma diferença de dois ou
três pontos entre `final` e `melhor` não significa nada. Uma de 42 — `rainbow/completo`,
semente 1, `final` 43,50 contra `melhor` 86,13 — significa, e é exatamente o que a coluna
existe para mostrar.

### Por que a barra com busca não divide eixo com as outras

Pela mesma razão que ela não entra na curva: uma jogada com 32 simulações gasta dezenas de
avaliações de rede contra **uma** do PPO. Desenhá-las no mesmo eixo daria computação de
graça a quem busca. Ela está no painel porque é a resposta honesta a "qual eu levo para o
jogo", e vem marcada com o orçamento que a produziu.

Só entradas que cumprem o protocolo inteiro — 1.000 episódios e `completo=True` — contam.
Uma espiada de 200 episódios tem erro padrão ~2,2× o da oficial; uma medição que estourou
`MINUTOS_MAX` é uma amostra enviesada para episódios **curtos**, que são justamente os
ruins. As duas ficam gravadas em `busca` e nenhuma aparece na coluna: o registro guarda o
que foi medido, a arena publica o que cumpre a régua.

Medir com busca custa horas, então normalmente só uma semente foi medida sob o protocolo
inteiro. Isso aparece na figura como **hachura** e um `n=k` no rótulo — uma barra
sustentada por uma semente não pode ser desenhada como uma sustentada por três.

## Como uma execução é reprovada

O `Recorder` grava **sempre** — perder a curva no fim de um treino de horas seria o pior
desfecho possível. O que acontece é outro: as violações vão para
`meta["contract_violations"]`, `RunRecord.oficial` passa a ser `False`, e a arena lista a
execução como excluída, **com o motivo**. Excluir em silêncio seria pior que incluir.

```
$ python -m snakeai.arena --all
0 execuções oficiais, 6 curvas históricas
  [fora da arena] acer/resnet_tiny/seed0: avaliação final com 300 episódios, contrato exige 1000
```

## As curvas históricas

Os seis CSVs de 10.000 episódios do `colab-rl` entram por uma porta lateral:
`comparable=False` mais um `caveat` obrigatório explicando por quê. Elas aparecem **num
painel próprio**, com o eixo em episódios, em cinza tracejado — nunca no mesmo eixo x das
execuções novas. Plotá-las juntas fabricaria um eixo comum que não existe, que é o mesmo
pecado do gráfico de dois eixos y com outra roupa.

## A pasta da execução: o que ela tem, e o que ela permite

O contrato acima diz o que torna dois **números** comparáveis. Falta a outra metade: o que
torna um número **conferível**. Uma tabela de resultados só vale o que vale a possibilidade
de alguém a refazer, e por muito tempo este repositório publicava a tabela e guardava a
possibilidade em três lugares diferentes — os pesos numa pasta de trabalho, o `export/`
noutra, o estado do treino em lugar nenhum.

A regra agora é uma frase: **`runs/<algo>/<variante>/seed<N>/` é o repositório de
resultados daquela execução, e o que não estiver lá não existe.**

```
runs/<algo>/<variante>/seed<N>/
├── README.md              o model card: o número, o inventário, como conferir, o que falta
├── history.json           curva, config, `final`, `melhor`, `env_spec`, procedência
├── curva.png
├── episodio_s{7,21,42}.gif
├── modelos/
│   ├── last.keras         a rede do último passo — o número oficial sai daqui
│   ├── last.npz           pesos que não cabem no `.keras` (modelo do mundo, RND…)
│   │                      **e o estado dos otimizadores**
│   ├── last.json          passo global, curva e estado próprio do agente
│   └── best.{keras,npz,json}
└── export/{last,best}/
    ├── modelo_fp16.tflite
    ├── modelo_int8.tflite
    └── relatorio.json     tamanho, latência e **paridade de ação** contra o `.keras`
```

### Por que o estado dos otimizadores entra

A documentação do PyTorch separa duas coisas que o repositório tratava como uma: *salvar
para inferência* (só os pesos) e *salvar um checkpoint geral para inferência **e/ou**
retomar o treino* — que inclui o `state_dict` do otimizador, o passo e a perda, e é
"2 a 3 vezes maior". O `.zip` do Stable-Baselines3 faz o mesmo: dentro dele vão
`policy.pth`, **`policy.optimizer.pth`** e `pytorch_variables.pth`.

Sem os momentos do Adam, retomar não é retomar: o otimizador recomeça frio, o primeiro
passo é grande demais e a curva dá um degrau para baixo que se lê como defeito do
algoritmo. Isso é agora `base.py::_estado_otimizadores` e vai no `.npz`, sob o prefixo
`__opt__`. A conferência é estrita — se o número de variáveis gravadas não bater com o
número de variáveis construídas, o otimizador é ignorado **com aviso**, em vez de carregar
metade em silêncio.

O que **não** entra, e está declarado em cada model card:

* o **buffer de replay**. É gigante (os do DQN e do Rainbow passam do GB) e o padrão da
  indústria também o deixa de fora: o SB3 tem um `save_replay_buffer` separado, justamente
  porque ninguém quer 5 GB por checkpoint. Quem retomar recomeça a coletar com a rede
  treinada, e os primeiros milhares de passos saem de uma amostra mais pobre;
* os **pré-condicionadores de segunda ordem** — os fatores K-FAC do ACKTR e do LBC, os do
  EK-FAC do ACEKTR, as matrizes de Kronecker do SINGD. Reconstroem sozinhos em algumas
  centenas de atualizações; o que se perde é um aquecimento frio, não a execução.

### Por que o `export/` entra

Ele já ficou de fora, com o argumento de que o `.tflite` é derivado dos mesmos `.keras` e
duplicá-lo punha o mesmo modelo em três formatos numa pasta que se versiona. O argumento
estava errado no que importa: **duplicação de bytes se resolve com `.gitignore`; artefato
perdido, não.** O que ficava numa pasta de trabalho do Kaggle sumia com a sessão, não
entrava no `.zip` e não chegava a quem recebia a pasta. Hoje os binários continuam fora do
git (`*.tflite`), e o `relatorio.json` — 1 KB, a única evidência de que o `.tflite` decide a
mesma ação que o `.keras` — **entra**.

### O caminho de volta: da pasta ao número

```bash
python tools/reavaliar.py runs/soap/resnet_small/seed0
python tools/reavaliar.py runs/soap/resnet_small/seed0 --modelo best --json
```

O script não confia em nada além da pasta: reconstrói o agente pelo `config` gravado,
avisa quais campos do config sumiram ou nasceram desde a execução, confere a contagem de
parâmetros, carrega o checkpoint pelo caminho completo quando ele existe e só pelos pesos
quando não, e roda o protocolo. É o caminho genérico que faltava entre `RESULTADOS.md` e
`modelos/`.

Ele aceita as pastas antigas de propósito. Dezenas das execuções publicadas têm
`modelos/<tag>.keras` e nada mais — recusá-las seria construir um validador que não valida
nenhum dos resultados publicados.

### Reproduzir não é reproduzir bit a bit

O protocolo é determinístico: 1.000 episódios, semente 123, `argmax`. Isso garante que a
**mesma máquina** dê sempre o mesmo número. Não garante que o número atravesse a troca de
hardware, e a diferença é grande o bastante para ter derrubado a primeira versão do
veredito do `reavaliar.py`.

A cadeia, medida no `soap/resnet_small/seed0`:

1. a mesma convolução em float32 soma na ordem que o kernel escolher, e a ordem do cuDNN
   numa GPU não é a da BLAS numa CPU. A diferença nos logits fica entre `1e-5` e `1e-4`;
2. a ação é um `argmax`. A margem mediana é `5,3` — enorme —, mas em ~0,1% dos passos ela
   é menor que `0,01`;
3. uma ação trocada muda o episódio inteiro dali para a frente. Perturbar o log-marginal em
   `±1e-6` não muda nada (84,4870, 4.172 passos de ambiente); em `±1e-4` já muda
   (84,1200 e 4.026 passos).

A execução foi gravada numa GPU, com TF 2.21.0, Keras 3.15.1 e assinatura
`2464fce3786fd31a`. Remedida numa CPU com **as mesmas** versões e a **mesma** assinatura,
dá 84,4870 contra 85,5500 — `Δ 1,06`, ou 1,3 erro padrão da média da própria amostra. O
`best` da mesma pasta erra por 1,06 também.

Daí o veredito ser condicional ao ambiente, e o `reavaliar.py` dizer qual regime está
usando:

| Situação | Exigência |
|---|---|
| Mesmas versões, mesma plataforma, mesmo nº de GPUs | igualdade **exata**; qualquer Δ é código, config ou pesos |
| Máquina diferente | `Δ ≤ k·σ/√n`, com `k = 2` por padrão (`--k`) |
| Agente que amostra na avaliação (DreamerV3) | a banda, sempre |

Para o artigo, a consequência prática é uma linha: **o número da tabela é reproduzível bit
a bit na máquina em que foi medido, e dentro de dois erros padrão em qualquer outra.** O
`meta` de cada `history.json` guarda versões, plataforma e aceleradores exatamente para
que essa frase seja conferível, e o model card os repete na pasta.

### O model card

`snakeai.record.model_card` gera o `README.md` da pasta a cada `Recorder.save()` —
inclusive nas gravações parciais do meio do treino, para que uma execução interrompida se
descreva como interrompida. Ele responde, na ordem: que número é este, se ele entra na
arena (e se não, por quê), o que tem na pasta com os tamanhos lidos do disco, como
conferir, como retomar e **o que não volta ao retomar**, e a procedência completa.

As execuções anteriores ao mecanismo foram preenchidas com `python tools/model_cards.py`;
`--conferir` é o modo de porteiro, e `tests/test_record.py::test_every_published_run_has_an_up_to_date_card`
o chama para que nenhuma pasta seja publicada muda.

## Mudar o contrato

É permitido, e deve ser consciente. `tests/test_record.py::test_contract_constant_is_the_documented_one`
quebra quando alguém mexe em `CONTRATO`, obrigando a mudança a ser deliberada — e a mudança
**invalida o histórico**: execuções gravadas sob o contrato antigo deixam de ser comparáveis
com as novas, exatamente como as de 2019.
