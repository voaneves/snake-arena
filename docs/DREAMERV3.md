# DreamerV3 — duas execuções, seis desvios, e o que sobrou do paper

O DreamerV3 fechou a primeira execução do orçamento oficial em **36,98**, o número mais
baixo entre os braços principais da arena. Corrigidos os seis desvios que a comparação com
a implementação de referência encontrou, a segunda fechou em **64,37**. Este documento é a
autópsia das duas, na ordem em que aconteceram: §0 a §5 são a primeira, §6 é o resultado
das correções, e §7 é a auditoria contra o paper do que ainda falta.

A referência é [`sven1977/dreamer_v3`](https://github.com/sven1977/dreamer_v3) — a
implementação em TensorFlow/Keras do DreamerV3 (Hafner et al., 2023), a mesma pilha deste
repositório, o que torna a comparação linha a linha possível sem traduzir de PyTorch.
Citações `arquivo:linha` sem prefixo são de `snakeai/`; as com `ref:` são da referência.

---

## 0. O que a primeira execução mediu

`runs/dreamerv3/dreamer_small/seed0/history.json` · 5.000.192 passos · 198.403 parâmetros ·
1 h 42 min de GPU

| | |
|---|---:|
| score final (1.000 episódios, guloso, sem filtro) | **36,98** |
| mediana dos outros braços principais | ~78 |
| piso aleatório · teto do tabuleiro | 1,21 · 97 |
| fim por fome · por colisão | 2,3% · 97,7% |
| passos de gradiente no total | **39.064** |

Duas observações fecham o diagnóstico antes de qualquer leitura de código.

**A curva de avaliação é uma reta até o último ponto.**

```
   1 k   250 k   500 k   750 k     1 M     2 M     3 M     4 M   4,5 M  4,75 M     5 M
 1,136   0,026   0,567   2,653   7,331  22,005  27,782  31,746  33,931  36,360  36,978
```

Os últimos três pontos sobem 2,4 e 0,6; o último milhão inteiro rende 5,2 pontos e não
mostra sinal de dobra. Uma curva que ainda sobe em linha reta no fim do orçamento **não
terminou de aprender** — ela ficou sem atualizações. É o §1.

**A entropia do sonho colapsou antes dos 550 mil passos e nunca voltou.**

| passos | 51 k | 503 k | 553 k | 1 M | 2,5 M | 5 M |
|---|---:|---:|---:|---:|---:|---:|
| `ent_sonho` (máximo com 3 ações: **1,099**) | 1,095 | 0,402 | **0,189** | 0,341 | 0,170 | 0,140 |
| `recon` | 30,4 | 7,6 | 6,6 | 2,1 | 4,5 | 4,0 |
| `kl_dyn` | 1,04 | 4,92 | 4,86 | 5,11 | 8,04 | 8,12 |

O ator se comprometeu com uma política enquanto o modelo do mundo ainda tinha `recon = 6,6`
— e passou os 4,5 milhões de passos seguintes refinando dentro de um compromisso tomado
cedo demais. É o §2.4. A linha da KL, subindo de 1,0 para 8,1 e ficando lá, é o §2.1: os
free bits nunca chegaram a morder.

Uma terceira, menor: `rew_sonho` fecha em **0,027** contra uma recompensa real de
36,07/712 = **0,051** por passo. O sonho subestima o mundo por um fator de dois.

E uma coisa que **não** é o problema: a fome. Ela foi de 87% dos episódios no começo para
2,3% no fim. O relato inicial de "100% de fome em 1 M" era um retrato de um agente ainda no
meio da subida (aos 1 M a avaliação era 7,3), não um modo de falha estável.

---

## 1. O orçamento de gradiente

`dreamerv3.py` (`train_ratio`, `num_envs`, `memory_size`) · `ref:examples/*.yaml:18` ·
`ref:run_experiment.py:131-132`

| | antes | depois | referência |
|---|---:|---:|---:|
| `train_ratio` | 4 | **16** | 512 – 1024 (*todos* os `examples/*.yaml`) |
| `num_envs` | 64 | **256** | — |
| `memory_size` (por ambiente) | 8.000 | **2.000** | — |
| passos de gradiente em 5 M | 39.064 | **156.288** | ~5.000.000 |
| transições revisitadas | 20 M | **80 M** | 2,5 G |

A conta que produz o número da esquerda:

```
train_steps = round(train_ratio · collect_steps · num_envs / (batch_size · seq_len))
            = round(4 · 16 · 64 / (16 · 32))  =  8      # por iteração de 1.024 passos
```

4.883 iterações, oito atualizações cada. O DreamerV3 do Atari-100k faz uma atualização **por
passo de ambiente** — razão 1024 sobre lotes de 1.024 transições — e é apresentado como um
algoritmo de eficiência de amostra justamente porque gasta computação nessa proporção.

Razão 512 sobre os 5 M do `CONTRATO` daria 2,5 bilhões de transições reproduzidas, o que não
cabe no relógio de ninguém. 16 é o que cabe: quadruplica as atualizações e deve levar a
execução de 1 h 42 para ~4 h — mais cara que o PPO (0,8 h) e ainda **abaixo** do AlphaZero
(7 h) e do MuZero (13 h), os outros dois agentes com modelo. Se a curva continuar reta em
36,98 com quatro vezes mais gradiente, a hipótese do orçamento cai e sobra a arquitetura;
32 é o próximo degrau, e o custo dele já é o do MuZero.

`num_envs` sobe junto porque a razão é **derivada**: 256 ambientes compram os mesmos 5 M
passos com um quarto das chamadas de modelo na coleta, que é onde a GPU ficava ociosa
(§2.12 do [`REVISAO_ALGORITMOS.md`](REVISAO_ALGORITMOS.md)). E `memory_size` desce na mesma
proporção porque o que importa é o produto: 256 × 2.000 = 512 mil transições, exatamente o
que 64 × 8.000 dava, na mesma ~1 GB de RAM.

**`seq_len` fica em 32**, contra os 64 da referência, e isso é desvio declarado. O `T = 64`
de lá é para o Atari, onde um episódio dura dezenas de milhares de passos; aqui o episódio
médio no começo do treino tem 142. Dobrar a janela metade os passos de gradiente para a
mesma razão, e o que a curva pede é o contrário. Nada no log implica a janela.

---

## 2. Os seis desvios do canônico

Cada um tem um teste em `tests/test_dreamer.py`, na seção do fim do arquivo.

### 2.1 Free bits aplicado **depois** da média
`_perda_modelo` · `ref:losses/world_model_losses.py:118-146`

```python
kl_dyn = tf.maximum(cfg.kl_free, tf.reduce_mean(self._kl(...)))       # era
kl_dyn = tf.reduce_mean(tf.maximum(cfg.kl_free, self._kl(...)))       # é
```

O paper clipa a KL **de cada elemento** abaixo de 1 nat, para desligar o termo onde ele já
está bem minimizado. Clipar a média faz duas coisas erradas ao mesmo tempo:

* enquanto a média está acima de 1 nat, o clipping não morde em elemento nenhum — e a
  execução ficou entre 4,9 e 8,1 nats do início ao fim, ou seja, os free bits estavam
  **desligados na prática** durante os 5 milhões de passos;
* quando a média cruza 1, o termo vira a **constante** `1.0` e o gradiente é exatamente
  zero — para todos os elementos de uma vez, inclusive os que ainda estavam longe do piso.
  Bang-bang no lugar de um piso.

O segundo é o que o teste tranca, porque é o que nenhum número reportado denunciava: os dois
lados imprimem `kl_dyn = 1,0`, e só a derivada difere.

### 2.2 Retornos λ e baseline do ator vinham do crítico **lento**
`_perda_ator_critico` · `ref:training/train_one_step.py:160-167` ·
`ref:losses/actor_loss.py:compute_scaled_value_targets`

```python
v_alvo = symexp(de_two_hot(self.critico_alvo(plano), self.bins))      # era
lg_v = self.critico(plano)                                            # é
v = symexp(de_two_hot(lg_v, self.bins))
```

A referência passa `dream_data["values_dreamed_t0_to_H_B"]` — o **crítico rápido** — tanto
para `compute_value_targets` quanto como `value_predictions` da vantagem. A EMA entra num
lugar só: o regularizador da perda do crítico (o `-dist.log_prob(sg(slow(traj).mean()))` do
repositório do Danijar). Isto resolve o `?` da §2.10 do
[`REVISAO_ALGORITMOS.md`](REVISAO_ALGORITMOS.md): era o **DreamerV2** que bootstrapava do
crítico lento.

Com `critico_ema = 0,98`, o alvo carregava ~50 atualizações de defasagem sobre um crítico
que já estava sendo treinado devagar pelo §1. A correção também economiza uma passada: as
primeiras `H·N` linhas de `plano` já são os estados que a perda do crítico precisa, então
o mesmo forward serve para o alvo, o baseline e os logits.

### 2.3 `critico_alvo` nascia de outro sorteio
`__init__` · `ref:models/critic_network.py:84-91`

A referência tem `init_ema()`, que copia os pesos do crítico rápido para o lento na
construção. Aqui os dois nasciam de inicializações independentes e só convergiam pela EMA —
~200 atualizações com `d = 0,98`, durante as quais o regularizador do crítico puxava para
uma rede aleatória sem relação nenhuma com a que estava sendo treinada. Uma linha:
`self.critico_alvo.set_weights(self.critico.get_weights())`.

### 2.4 `unimix` nunca chegava ao ator
`_passo_de_politica`, `_sonha`, `PoliticaRecorrente.__call__` ·
`nets/dreamer.unimix_acoes` · `ref:models/actor_network.py:82-95`

O docstring de `nets/dreamer.py` dizia "toda categórica recebe 1% de uniforme". No código só
as latentes do RSSM recebiam. A referência é explícita, e cita o paper na própria linha:

```python
action_probs = 0.99 * action_probs + 0.01 * (1.0 / self.action_space.n)
action_logits = tf.math.log(action_probs)
```

É o desvio com a assinatura mais clara no log: `ent_sonho` de 1,095 para 0,189 antes dos 550
mil passos, e nunca mais acima de 0,4. Com três ações e `ent_coef = 3e-4`, uma vez saturado
o ator para de receber gradiente das ações que não escolhe — e a REINFORCE não tem como
descobrir que uma delas era melhor.

A diferença em relação ao ator da referência é a máscara. Este ambiente apresenta ao ator só
as ações que não matam no passo seguinte, e misturar uniforme **antes** disso poria 1% de
massa em movimento suicida: o agente morreria de propósito uma vez a cada cem passos. Então
`unimix_acoes` mistura uniforme sobre as **legais**, `mistura · m / |m|`, e devolve as
ilegais a `MASK_NEG`. Como a mistura é igual entre as legais, ela não muda o `argmax` — a
avaliação gulosa continua medindo exatamente a mesma coisa.

### 2.5 A `−0,5` da fome envenenava a cabeça de recompensa
`collect`, `_perda_modelo`, `memory/sequencia.SequenceBuffer` ·
[`REVISAO_ALGORITMOS.md`](REVISAO_ALGORITMOS.md) §1.1

O `collect` acertava metade — `cont[trunc_idx] = 1.0`, com o comentário certo ao lado:
ensinar `cont = 0` na fome é ensinar uma taxa de risco constante a uma cabeça que **não
enxerga** o relógio, porque ele não está nos 5 canais do contrato.

O que passou é que a mesma coisa acontecia pela outra cabeça. `vec_snake.py:307` faz
`reward -= starved · 0.5`, e essa recompensa ia para o buffer sem marcação. A cabeça de
recompensa é condicionada em `(s, a)` e também não vê a fome: para ela, estados
visualmente idênticos rendem `0` em 99% das vezes e `−0,5` ocasionalmente, sem causa
observável. Ela aprende o único ajuste possível — uma recompensa de fundo negativa
constante, espalhada por todo o espaço de estados.

A correção é um terceiro campo no `SequenceBuffer`, e a separação que ele força é a mesma
do §2.13 (`done` contra `fim`, o defeito que custou o Rainbow inteiro):

| campo | significa | na morte por fome |
|---|---|---|
| `first` | fronteira de episódio — zera o latente | `1` no passo **seguinte** |
| `cont` | terminação — corta o retorno | `1` (o episódio continuaria) |
| `trunc` | truncamento — a recompensa tem causa invisível | `1` |

`_perda_modelo` usa `1 − trunc` como peso do alvo da cabeça de recompensa. A observação e a
continuação daquele passo continuam valendo: só a recompensa sai.

### 2.6 `clipnorm` do Keras é por variável, não norma global
`__init__`, `otimizadores.cria_otimizador` · `ref:training/train_one_step.py:82,216-227`

`clipnorm` no Keras clipa **cada tensor de gradiente separadamente**. Com o limite em 100 e
dezenas de variáveis, nenhum tensor individual chega perto: o limite estava inativo. A norma
global de um RSSM recorrente desenrolado por 32 passos, essa sim passa de 100 — que é
exatamente o caso que ele deveria cobrir. `cria_otimizador` ganhou `global_clipnorm`, que
vale para quem quiser, e o Dreamer passou a usá-lo.

### 2.7 `adamw` com decaimento de peso, e um `epsilon` só
`DreamerV3Config` · `ref:models/world_model.py:124` · `ref:models/actor_network.py:60`

A referência usa Adam **puro**, com `epsilon` diferente por rede: `1e-8` no modelo do mundo,
`1e-5` no ator e no crítico. Aqui os três saíam de `cria_otimizador("adamw", ...)`, cujo
padrão é `weight_decay = 1e-4`. Encolhimento contínuo sobre uma recorrência ao longo de
dezenas de milhares de atualizações não é neutro, e não estava declarado como desvio em
lugar nenhum.

### 2.8 Pesos do sonho sem o γ
`_perda_ator_critico` · `ref:models/dreamer_model.py:262`

```python
pesos = cumprod(concat([ones, cont[:-1]]))                    # era
pesos = cumprod(γ · concat([ones, cont[:-1]])) / γ            # é
```

O comentário antigo justificava a omissão ("o γ já está dentro dos retornos"), e as duas
grandezas de fato são diferentes — mas por isso mesmo uma não substitui a outra: o γ do
retorno desconta **dentro** de um retorno, o do peso desconta **entre** passos imaginados na
média da perda. Com `H = 15` e `γ = 0,997` a diferença é de ~4%; é o menor item da lista.

---

## 3. Um item da §2.10 que **não** era bug

> "Latente zerado a cada janela amostrada do buffer, mesmo no meio de um episódio, sem carry
> nem burn-in."

A referência faz igual: `ref:models/world_model.py:240-253` reinicia de `initial_states` no
início de **toda** janela amostrada, e o `is_first` só zera de novo nas fronteiras internas.
Não há carry entre lotes nem burn-in no caminho de treino — `dream_trajectory_with_burn_in`
existe, mas é ferramenta de diagnóstico, chamada de `run_experiment.py` para inspeção, não
do `train_one_step`.

A única diferença é o comprimento da janela, e ela está tratada na §1 como desvio declarado.

---

## 4. O que continua em aberto

**A fome é invisível por contrato.** O §2.5 tira o envenenamento da cabeça de recompensa;
não cria a informação que não está nos 5 canais. Um modelo do mundo só pode sonhar o que a
observação carrega, e inanição não existe no sonho — é a nota que `vec_snake.py` já traz no
docstring de `canal_fome`, e é a diferença entre o Dreamer e os sem-modelo, que toleram a
fome invisível porque o retorno **real** os pune de qualquer jeito.

Na execução medida isso não é o gargalo (2,3% de fim por fome contra 97,7% de colisão), o
que rebaixa a hipótese sem eliminá-la: o custo pode estar no valor aprendido, não na causa
da morte. As três respostas possíveis continuam sendo o sexto canal
([`CANAL_DE_FOME.md`](CANAL_DE_FOME.md), com precedente ruim: 7,8 pontos **abaixo** no PPO),
um escalar concatenado depois do tronco (§2.11), e aceitar. O plano assume a terceira.

**A representação.** 97,7% de fim por colisão num agente que come 37 vezes é o modo de
falha de fim de jogo — a cobra se encurrala. Se o orçamento não fechar a distância, é aqui
que a próxima autópsia começa, e a §2.11 do [`REVISAO_ALGORITMOS.md`](REVISAO_ALGORITMOS.md)
já tem as duas hipóteses formuladas (a rotação que não centra a cabeça, e a cabeça de
política linear).

---

## 5. O que eu disse para olhar no log da execução seguinte

| sinal | 1ª execução | esperado | **2ª execução** |
|---|---:|---|---:|
| `ent_sonho` aos 500 k | 0,402 | acima de 0,6 | **0,29** ✗ |
| `kl_dyn` | 4,9 → 8,1 | cair depois do pico | 7,3 → 8,9 → 7,8 ✗ |
| `rew_sonho` / recompensa real | 0,53 | acima de 0,8 | **0,63** ~ |
| curva de avaliação no último milhão | +5,2 | **dobrar** | **+10,3** ✗ |
| `train_ratio` | 3,98 | ~16 | **15,94** ✓ |

Quatro das cinco previsões erraram, e a §6 explica o que isso quer dizer.

---

## 6. O que as correções deram: 36,98 → 64,37

`runs/dreamerv3/dreamer_small/seed0` · a execução anterior está preservada em
`runs/dreamerv3/dreamer_small_antigo/seed0`

| | 1ª | 2ª |
|---|---:|---:|
| score final (1.000 episódios, guloso, sem filtro) | 36,98 | **64,37** |
| melhor checkpoint | 36,98 | **64,89** (4,75 M) |
| fim por fome | 2,3% | **0,1%** |
| passos por episódio | 712 | **832** |
| tempo de parede | 1 h 42 | 6 h 04 |
| passos de gradiente | 39.064 | 156.288 |

```
        1 M     2 M     3 M     4 M   4,5 M  4,75 M     5 M
1ª     7,33   22,01   27,78   31,75   33,93   36,36   36,98
2ª    27,37   43,07   51,68   54,07   62,39   64,89   64,37
```

Na arena isso tira o DreamerV3 do último lugar entre os braços principais e o põe no meio
da tabela — acima de DQN (48,2), MuZero (69,7 é o melhor braço dele, mas 49,3 no
`unroll5`) e LBC, abaixo de PPO (82,3), SOAP (86,0), ACKTR e ACER (~90).

**O que as previsões erradas dizem.** As três que falharam falharam na mesma direção: a
entropia continua colapsando cedo, a KL continua alta, e a curva continua sem dobrar — só
que agora ela sobe **10,3 pontos no último milhão**, o dobro de antes. Isto não é o sinal
de um agente que chegou ao teto da arquitetura; é o de um que está limitado por otimização
com uma inclinação maior do que antes. A hipótese do orçamento não caiu: ela ficou mais
forte. E a entropia baixa deixou de ser sintoma — 0,21 aos 1 M **com score 27,4** é uma
política confiante e boa, contra 0,34 com score 7,3 na execução anterior. O piso do unimix
com três ações é 0,045, e nenhuma das duas chegou perto dele.

---

## 7. Auditoria contra o paper: o que ainda falta

Com os seis desvios fechados, sobrou o que a comparação linha a linha encontrou e o plano
anterior não cobriu. Tudo aqui é **braço de ablação** (`91_dreamerv3_ablacoes`): o
`09_dreamerv3` continua sendo o que produziu 64,37, e é o controle.

### 7.1 Os quatro que faltam

**(a) O modelo do mundo tem limite de gradiente próprio, e é 10× maior.**
`ref:run_experiment.py:246-250`

```python
world_model_grad_clip = 1000.0
critic_grad_clip = 100.0
actor_grad_clip = 100.0
```

Aqui os três herdam `max_grad_norm = 100`. Isso era inofensivo enquanto o `clipnorm` do
Keras cortava por tensor e nunca mordia; virou um limite de verdade quando a §2.6 o trocou
por norma global — ou seja, o conserto ligou um limite com o número errado. Medido no
tamanho de lote do contrato (`batch_size=16`, `seq_len=32`), 24 atualizações consecutivas:

| rede | mín | mediana | máx | acima de 100 |
|---|---:|---:|---:|---:|
| **modelo do mundo** | 277,5 | **384,1** | 648,6 | **100%** |
| ator | 0,1 | 0,2 | 0,3 | 0% |
| crítico | 1,4 | 2,6 | 3,7 | 0% |

Todo passo do modelo do mundo sai escalado por ~0,26; o ator e o crítico nunca chegam perto
do limite deles. É o único item desta seção com medida direta, e o braço é `clip1000`.

A partir desta versão o registro grava `norma_modelo`, `norma_ator` e `norma_critico` — a
norma **antes** do corte —, para a próxima execução responder isso sozinha. Sem elas,
`max_grad_norm` é um número que ninguém consegue justificar a partir do registro: o passo
aplicado já saiu escalado e o log não guardava por quanto.

**(b) O latente é 32 × 32 em todos os tamanhos do paper.**
`ref:utils/model_dimensions.py`

`get_num_z_categoricals` e `get_num_z_classes` devolvem **32** de XXS a XL; o que escala com
o tamanho é `h` (128 → 4096), a largura densa (128 → 1024), o multiplicador da CNN (16 → 96)
e o número de camadas do MLP (1 → 5). O `dreamer_small` daqui encolheu o latente junto com o
resto, para 16 × 16 — sai de 256 para 1.024 dimensões de `z`, e `dim_estado` de 512 para
1.280. É o braço mais caro dos quatro e o único que muda a contagem de parâmetros
(`latente32x32`).

**(c) LayerNorm nas convoluções, não GroupNorm.**
`ref:models/components/cnn_atari.py:72-84` · `ref:models/components/conv_transpose_atari.py:76-118`

A referência usa `LayerNormalization` em toda parte, sempre na ordem `conv → norm → SiLU`
com `use_bias=False` na convolução. Aqui o encoder e o decoder usam
`GroupNormalization(groups=4)`; os MLPs já usam LayerNorm nos dois casos. Num tabuleiro
10×10 a diferença não é cosmética: a `GroupNormalization` normaliza por grupo de canais
**dentro de cada posição**, e a `LayerNormalization` normaliza sobre canais e posições de
uma vez — a segunda mistura informação espacial, a primeira não.

**(d) O bloco pré-GRU é um MLP, não uma projeção.**
`ref:models/components/sequence_model.py:36-41` · `ref:models/components/mlp.py:44-80`

A referência põe um `MLP` de uma camada antes da GRU, e `MLP` ali é
`Dense(use_bias=False) → LayerNorm → SiLU`. O comentário no código de lá registra que isso
vem do repositório do Danijar e **não** está no paper. Aqui era um `Dense` cru: a única porta
por onde `z` e a ação entram na recorrência era uma projeção linear de um one-hot esparso, e
a normalização que existe (dentro da `CelulaRecorrente`) só age depois de já ter somado `h`.

(c) e (d) andam juntos no braço `normas_do_paper`, e os quatro juntos no `fiel_ao_paper`.

### 7.2 Os três desvios que ficam, e o que cada um custou para descobrir

Nenhum destes vira braço: reverter seria desfazer um conserto que este repositório mediu.

| desvio | o paper | aqui | por quê |
|---|---|---|---|
| verossimilhança da reconstrução | erro quadrático em `symlog(o)` | **Bernoulli** nos três canais binários | acerto do canal de comida de **1,2% para 78%**, com peso 1,0 e nada ajustado (`diag_latente.json`) |
| cabeças de recompensa e continuação | `(h, z)` | `(h, z, a)` | o `VecSnake` congela a cabeça na morte, então a observação terminal é **idêntica** à anterior: `p_cont` media 0,9929 nos dois casos |
| encoder | convoluções com stride 2 | sem stride | num 10×10, subamostrar apaga o tabuleiro |

E os dois de orçamento, que são desvio declarado e não descuido: `train_ratio` 16 contra
512–1024, e `seq_len` 32 contra 64. Os dois têm braço (`razao32`, `janela64`) porque são
testáveis, não porque sejam bugs — o `T = 64` da referência é para episódios de Atari de
dezenas de milhares de passos, e dobrar a janela **metade** os passos de gradiente para a
mesma razão, que é o contrário do que a curva de §6 pede.

### 7.3 Três coisas que parecem faltar e não faltam

* **`start_is_terminated`.** A referência força `c_dreamed[0] = 1 − start_is_terminated`
  (`ref:models/dreamer_model.py:248-256`), para não sonhar a partir de um estado absorvente.
  Aqui o `VecSnake` reseta sozinho e o buffer **nunca contém** um estado pós-terminal: a
  guarda é um no-op neste ambiente. O estado com `cont = 0` no buffer é o último estado
  **real** do episódio, e sonhar a partir dele é legítimo.
* **`stop_gradient` nos estados que entram no ator durante o sonho.** A referência os
  para (`ref:models/dreamer_model.py:172-180`) porque usa ação *straight-through*
  diferenciável, e sem isso a REINFORCE criaria dependência das ações anteriores. Aqui a
  ação sai de `tf.random.categorical` → `tf.one_hot`, que não tem derivada: não existe
  caminho do estado de volta para o ator, e a parada seria decorativa.
* **O latente zerado a cada janela.** É a §3 deste documento: a referência faz igual.
