# MEME no snake-arena — o que foi implementado, o que foi adaptado, e por quê

Implementação de **MEME** (Kapturowski, Campos, Jiang, Rakićević, van Hasselt, Blundell &
Puigdomènech Badia, 2022 — *Human-level Atari 200x faster*,
[arXiv:2209.07550](https://arxiv.org/abs/2209.07550)) sobre o contrato deste repositório.

Código: `snakeai/agents/meme.py`, `snakeai/nets/meme.py`, `snakeai/nets/nfnet.py`,
`BanditUCBDescontado` em `snakeai/bandit.py`, `SequenciaPriorizada` em
`snakeai/memory/sequencia.py`. Notebook: `notebooks/13_meme.ipynb`. Testes:
`tests/test_meme.py`.

---

## 0. O que o paper é, em uma tabela

O MEME não é um algoritmo novo: é o Agent57 com sete consertos, cada um endereçando um
gargalo nomeado. O paper os rotula por tipo de limitação, e é assim que o código está
organizado — cada rótulo aparece no docstring da função que o implementa.

| | conserto | onde está | ligado/desligado por |
|---|---|---|---|
| `A1` | bootstrap pela rede online + região de confiança (eqs. 1–2) | `regiao_de_confianca()` | `bootstrap_online`, `alpha_confianca` |
| `A2` | Soft Watkins Q(λ) com tolerância `κ` (eqs. 3–4) | `coeficientes_soft_watkins()`, `soft_watkins()` | `kappa`, `lam` |
| `B1` | normalização do erro de TD por `σ_j` | `NormalizadorTD` | `normalizar_td`, `sigma_eps` |
| `B2` | treino de mistura cruzada (eq. 5) | `MEME._treinar` | `eta_mistura` |
| `C1` | tronco sem normalização, profundidade estocástica temporalmente consistente | `snakeai/nets/nfnet.py` | `net`, `taxa_drop` |
| `C2` | tronco compartilhado, perda combinada (eqs. 6–7) | `build_meme()`, `MEME._treinar` | — (estrutural) |
| `D` | destilação de política com restrição de KL (eq. 8) | `MEME._treinar` | `coef_destilacao`, `kl_max`, `tau_dist` |

Mais o que ele herda do Agent57, e sem o que nada disso significa nada: a família de `N`
políticas `(β_j, γ_j)` (eqs. 9–10), o meta-controlador bandit (Apêndice E), a recompensa
intrínseca NGU (Apêndice G), a arquitetura do Apêndice B — tronco, features não-visuais,
núcleo LSTM e cabeças — e o replay de sequências priorizadas com estado guardado.

Os hiperparâmetros padrão de `MEMEConfig` são os da **Tabela 2** do Apêndice A, campo a
campo, incluindo `Trace Length` 160, `Replay Period` 80, `Replay Ratio` 6,0, `Burn-in` 0 e
os três *learning rates*. O `Replay Ratio` é *samples per insert* e a unidade dos dois lados
é a **sequência** — a leitura em transições faz a razão sair pela metade, e foi o que as
três primeiras execuções rodaram (§8.4). Onde a tabela não diz (período da rede-alvo, corte de norma do
gradiente, as constantes do k-NN), o valor vem do trabalho de onde o componente veio — R2D2
e NGU — e está marcado como tal no `MEMEConfig`. Os desvios são os quatro do §7.

---

## 1. A errata da equação 10

A eq. 10, **como impressa**, é

```
γ_i = 1 − exp( (N−1−i)/(N−1)·log(1−γ_max) + i/(N−1)·log(1−γ_max) )
```

com `γ_max` nos dois termos — o que a torna constante e igual a `γ_max` para todo `i`. Não é
o que o paper quer, e ele mesmo mostra: o texto logo abaixo diz que os dois parâmetros são
*"the maximum and minimum discount factors"*, e a **Figura 6** desenha `γ` caindo de 0,9997
no índice 0 até 0,97 no índice 15. O segundo termo é `log(1−γ_min)`, e é assim que o Agent57
(Badia et al., 2020), de onde a família vem, a escreve.

`familia_beta_gamma()` implementa a versão corrigida e reproduz a Figura 6 nos dois eixos.
`tests/test_meme.py::test_a_errata_da_equacao_10_nao_foi_copiada` é o que trava a versão
impressa, e o modo de falha que ele impede não quebra nada: uma família degenerada treina,
loga e converge para um agente sem exploração dirigida nenhuma.

A eq. 9 está correta como impressa, incluindo o `8` dentro da sigmoide (o Agent57 usa 10, o
MEME usa 8) — e os `β` resultantes batem com o painel esquerdo da Figura 6.

---

## 2. A rede: o Apêndice B inteiro

```
 board ──► tronco NFNet ─┐
                         ├─► concat ──► LSTM ──┬─► concat(entrada, saída) ─┬─► Q_e   (B,16,3)
extras ──► Dense(192) ───┘       (núcleo)      │                           ├─► Q_i   (B,16,3)
                                               └───────────────────────────┴─► π_dist (B,16,3)
```

* **B.1** — tronco NFNet, `snakeai/nets/nfnet.py`, sem uma camada de normalização sequer;
* **B.2** — as seis features não-visuais: ação anterior, recompensa extrínseca anterior,
  `r^NGU` anterior, componente RND anterior, componente episódica anterior e o *embedding*
  de predição de ação. Projetadas numa camada linear de largura `largura` com ativação e
  **concatenadas** com a saída do tronco, que é literalmente o que o apêndice descreve. A
  ordem do vetor está fixada em `FATIAS_EXTRAS` para quem monta e quem consome não
  divergirem em silêncio;
* **B.3** — núcleo LSTM. A saída é concatenada com a **entrada** do núcleo antes das
  cabeças, que é o que dá a elas acesso ao presente sem passar pela memória;
* **B.4** — cabeças *dueling* separadas para `Q_e` e `Q_i` e uma MLP para `π_dist`, todas
  com duas camadas ocultas e saída `n_ações × n_misturas`.

`build_meme` devolve o modelo de **um passo** e as três peças que o compõem — encoder,
célula e cabeças — porque o learner precisa das peças separadas: o encoder e as cabeças
rodam uma vez sobre a janela achatada em `(B·T, ...)` e só a `LSTMCell` entra num laço sobre
`T`. Rodar o modelo composto `T` vezes daria o mesmo resultado e multiplicaria por `T` os
lançamentos de kernel do tronco e das cabeças, onde estão 95% das operações. É por isso que
manter os 160 passos da Tabela 2 sai pelo mesmo preço que 80.
`test_o_desenrolar_em_lote_e_o_passo_a_passo_dao_o_mesmo` é o que garante que as duas formas
não divirjam — se divergirem, o agente treina uma rede e joga com outra, e nada quebra.

### O estado guardado

O replay guarda `(h, c)` de **cada** passo. É o que `Burn-in = 0` da Tabela 2 pressupõe: com
burn-in zero e sem estado guardado sobraria o *zero start state*, que faz o learner
desenrolar a janela a partir de uma memória vazia enquanto o ator a percorreu com a memória
cheia — exatamente o descasamento que Kapturowski et al. (2018) mediram e que motivou as
duas técnicas. Custa `2·192` floats por passo, contra os 500 da observação.

As **sequências atravessam fronteira de episódio**, e o campo `first` zera a memória ali. O
Apêndice D diz que elas *"never cross episode boundaries"*, o que no Atari é gratuito — um
episódio dura dezenas de milhares de passos e uma janela de 160 nunca esbarra numa
fronteira. Num Snake 10×10 o episódio médio no começo do treino tem ~15 passos: a regra do
paper deixaria a memória **vazia** durante o primeiro milhão de passos, que é justamente
onde a eficiência de amostra do MEME deveria aparecer.

### O bootstrap por política dos episódios truncados

O `VecSnake` marca `done` quando a cobra morre de fome, mas isso é **truncamento**, não
terminação (`docs/REVISAO_ALGORITMOS.md` §1.1). Para uma família de políticas o conserto
padrão não basta: o truncamento é o mesmo para as 16, mas `γ_j·V_j(s_final)` não é. A
memória guarda um campo `boot` de forma `(passos, P)` com esse valor por política, calculado
na inserção com uma passada extra sobre `info["final_obs"]` — a partir do estado recorrente
e das features que a política **teria** no passo seguinte, que é o estado em que o episódio
continuaria. São 16 floats por passo contra os 500 da observação. Sem ele, todo episódio
encerrado por fome ensinaria às 16 políticas que o mundo acaba ali.

### O último passo da janela não entra na perda

A recursão do Soft Watkins Q(λ) precisa de um ponto de partida, e ele é `G_{T-1} = V_{T-1}`:
o valor do último estado da janela, que é o **bootstrap** da recursão e não uma estimativa
de retorno. Se esse passo entrar na perda, o alvo dele é `Q(x, a_t) → E_π[Q(x, ·)]` — uma
pressão para a política ficar indiferente entre as ações, aplicada uma vez a cada `T`
passos, sem nenhuma recompensa por trás. É um viés pequeno e silencioso, e o sintoma seria
uma entropia da política que não desce. O último passo fica fora da perda, fora da
prioridade e fora do `σ^lote` da `B1`.

---

## 3. O tronco, e o que "sem normalização" significa aqui

O `C1` troca o tronco por uma variante da NFNet porque *"several commonly used normalization
layers are in fact detrimental to performance in our setting"*. `snakeai/nets/nfnet.py`
implementa a NFNet — padronização escalada de pesos (Qiao et al., 2019), escalonamento
analítico de variância `Var ← Var + α²`, SkipInit, Squeeze-Excite e profundidade estocástica
— registrada como `nfnet_tiny`/`nfnet_small`/`nfnet_base` e disponível para **qualquer**
agente do repositório.

**`nfnet_small` é o padrão do MEME**, e não o `resnet_small` do contrato. O precedente é o
DreamerV3, cujo braço principal também roda o tronco dele: nos dois casos o tronco é parte
do algoritmo, e trocá-lo apagaria um dos consertos que o paper mede. Como a variante da
execução leva o nome do tronco, `meme/nfnet_small` e `meme/resnet_small` nunca se misturam
na arena — e o segundo existe justamente para ser o par comparável com os outros doze.
`nfnet_small` tem 131k parâmetros contra os 127k do `resnet_small`: a diferença entre os
dois braços é de **normalização**, não de capacidade.

Fora do tronco, o que é do MEME também não normaliza: a projeção do tronco, a projeção das
features e as três cabeças usam `DensaPadronizada` e nenhuma camada de normalização.

### A máscara de profundidade estocástica

O paper é específico: reamostrar a máscara a cada passo de tempo injeta ruído nos valores de
bootstrap e aumenta a variância do estimador de retorno, então a máscara é *"fixed over the
length of each training trajectory"*.

Aqui uma atualização processa um lote de sequências **achatado** em `(B·T, ...)`. Uma
máscara por linha sortearia um membro do conjunto diferente a cada passo de tempo —
exatamente o que o paper proíbe. `ProfundidadeEstocastica` sorteia **uma máscara para o lote
inteiro**: fixa ao longo de cada trajetória, que é a exigência. O preço é que todas as
sequências do lote veem o mesmo membro do conjunto, onde o paper permitiria uma por
sequência.

Fora do treino a profundidade estocástica está sempre desligada: o protocolo de avaliação é
determinístico por contrato. O paper considerou fixá-la na hora de agir (uma Thompson
amostragem aproximada) e **descartou** — Apêndice H.2.

---

## 4. O membro avaliado, e como ele é avaliado

O Apêndice D manda o avaliador perguntar ao bandit qual é o braço guloso. Esse braço não se
recupera de um `.keras` sozinho, e o número da arena precisa ser reproduzível pelo arquivo —
é a mesma decisão que o LBC tomou com `indice_alvo`. Aqui a política medida é o membro
**0**: `β_0 = 0`, a única treinada **só** na recompensa do jogo, com `γ = γ_max = 0,9997`. O
braço que o bandit de fato preferiu sai no registro como `mab_braco_top`, então a diferença
entre o que se mediu e o que o bandit escolheria é visível sem ser silenciosa.

**A avaliação roda o NGU**, como os *evaluators* do Apêndice D (*"Obtain `x_t` and `r_t^NGU`
from the inference model"*). `PoliticaMEME` carrega o estado da LSTM, as features do passo
anterior e as três componentes da recompensa intrínseca, e por isso a avaliação custa três
redes por passo em vez de uma, mais o k-NN. Alimentar zeros nesses canais seria mais barato e
mediria uma política que nenhum passo do treino produziu.

Isso torna a política **dependente de mais que o `.keras`** — ela precisa das redes de RND e
de predição de ação, que moram no `.npz` ao lado. A pasta da execução continua
autossuficiente (`copiar_modelos` leva os dois arquivos), e `politica_de_checkpoint` troca os
pesos no lugar para medir o `best`, que é o mesmo arranjo do DreamerV3. O que não é possível
é jogar a partir do `.keras` sozinho; é por isso que a paridade de ação contra o `.tflite`
não é conferida — um `.tflite` alimentado só com a observação não reproduz uma política cuja
ação depende de estado interno, e "as ações batem" seria uma afirmação sobre outra coisa.

O caminho de exportação foi consertado para isso: `snakeai/export.py` monta a sondagem a
partir das entradas que **o modelo declara**, em vez de assumir um tabuleiro. A versão
anterior estourava não só aqui — o `09_dreamerv3` também, na penúltima célula, depois do
treino inteiro, porque o `self.model` dele é o ator e o ator recebe o latente.

---

## 5. O `ε` com que o agente age — o risco declarado

O paper age por `G_ε(π_dist)`, a política gulosa da cabeça destilada, e o único `ε` que ele
nomeia é `10⁻⁴`, descrito como *"a simple regularizer to prevent the policy logits from
growing too large"*. Levado ao pé da letra — e é o padrão aqui, `epsilon_acao = 1e-4` — o
comportamento é **quase determinístico**, e quem explora é inteiramente `β_j·r_i` e a
diversidade da família.

Isso é seguro no Atari e não é seguro aqui, por um motivo já medido neste repositório: uma
política determinística num tabuleiro 10×10 entra em ciclo e morre de fome em 100% dos
episódios, e a curva fica plana sem que nada quebre. Foi o que aconteceu com o membro `π2`
do LBC (`docs/LBC.md`), que com `γ = 0,999` aprendeu que não terminar vale mais que morrer:
a colisão custa −1 agora e a fome custa −0,5 daqui a mil passos.

O MEME agrava os dois lados: `γ_max = 0,9997` é o maior desconto de qualquer agente deste
repositório, e `ε = 10⁻⁴` é a menor aleatoriedade de comportamento. Os dois botões são
`epsilon_acao` e `gamma_max`; ambos são desvios do paper e ambos ganham marca na variante,
então uma execução ajustada nunca divide identidade com a padrão.

> **Errata, setembro de 2026.** Este parágrafo previa o modo de falha certo e o **mecanismo
> errado**. A previsão era: "se `frac_fome` colar em 100% depois do primeiro milhão de
> passos, é o `ε` — a política determinística entra em ciclo". As três execuções deram
> `fim_fome` de 88% a 99%, e a autópsia diz que não houve ciclo nem atrator: a fome já
> estava em 97% no passo 56 k, com score 0,6, e *caiu* ao longo do treino. O teto é
> eficiência de rota (35–44 passos por comida contra um ótimo de 5–7), e a fome é a
> consequência aritmética. Isso reordena os dois botões — `gamma_max` na frente,
> `epsilon_acao` atrás. Ver §8.

---

## 6. A recompensa intrínseca NGU: duas leituras, um piso e uma compressão

O componente inteiro é herdado do NGU (Badia et al., 2019) e o MEME só o cita; as constantes
`k = 10`, `c = 10⁻³`, `ε = 10⁻³`, `ξ = 8·10⁻³` e `s_m = 8` não estão na Tabela 2 e vêm de lá.
Três coisas precisaram de decisão.

**O `α` da eq. 13.** Impressa, ela é `α_t = (err − μ_e)/σ_e` — média zero. A eq. 12 então faz
`min(max(α, 1), L)`, e com `α` de média zero isso vale 1 em ~84% dos passos: o modulador de
longo prazo ficaria inerte quase sempre, que não pode ser a intenção de um termo com um
limiar de corte próprio na tabela (`RND Clip Threshold = 5,0`). O NGU escreve
`α = 1 + (err − μ_e)/σ_e`, e é essa a forma implementada. O `RND Scale = 0,5` da Tabela 2 é
lido como o multiplicador do desvio:

```
α_t = 1 + 0,5·(err(x_t) − μ_e)/σ_e,   depois recortado em [1, 5]
```

A leitura alternativa — `RND Scale` como a fração de amostras usadas para treinar o preditor,
que é o parâmetro correspondente do RND original — é possível; foi descartada porque a
tabela lista os *learning rates* e o decaimento de peso do RND em campos próprios, e uma
fração de amostragem estaria mais perto deles do que do limiar de corte.

**O piso de `k` vizinhos.** O Algoritmo 1 calcula a pseudocontagem sobre os `k` vizinhos mais
próximos existentes na memória episódica, e a memória começa vazia a cada episódio. Com menos
de `k` vizinhos a soma tem menos termos, e a recompensa `1/(√Σ K + c)` sai **inflada por
construção** — no limite de um vizinho só, dez vezes o valor típico. No Atari isso é ruído:
são os 10 primeiros passos de um episódio de ~27 mil. Num Snake cujo episódio médio no começo
do treino tem ~15 passos, seria **quase todo passo do treino**. `MemoriaEpisodica` paga zero
enquanto a memória do episódio tiver menos de `k` entradas.

**A compressão das recompensas nas features.** O Apêndice B.2 alimenta a rede com as
recompensas do passo anterior. No Atari elas entram cortadas em ±1; aqui não. A extrínseca
vai de −1 a +2, mas a episódica do NGU fica em ~10 no regime normal e passa de 150 num estado
genuinamente novo — e um canal de entrada com essa faixa domina a primeira camada da projeção
de `extras` por construção, antes de qualquer aprendizado. As três passam por `comprime`, que
é a **mesma** `h(x)` que a Tabela 2 já usa para os valores: 150 vira 11,3, o sinal e a ordem
se preservam, e não entra hiperparâmetro novo.

---

## 7. Os desvios que sobraram

Cinco, e nenhum deles é um componente do paper que ficou de fora. Os sete consertos estão
implementados, e as eqs. 1, 2 e 4 e a Tabela 2 foram reconferidas contra o PDF em setembro
de 2026, campo a campo.

1. **Processo único.** O paper roda 64 atores com 2 threads, 5 avaliadores, um worker de
   bandit e um learner em máquinas separadas, com um servidor de inferência em lote no meio
   e o replay dividido em 8 shards com priorização independente (Apêndices D e F). Aqui os
   atores são o `VecSnake` vetorizado com `num_envs = 64` e o learner é o mesmo laço Python,
   com um único replay.

   O que isso **preserva**: a razão amostras-por-inserção (6,0), a troca de braço só no fim
   do episódio de cada ambiente, a separação entre os pesos que agem (online) e os que são
   reportados (a EMA com `η_eval = 0,995`), e as estatísticas de normalização no learner.

   O que isso **perde**: a defasagem entre os pesos do ator e os do learner, que no paper é
   uma fonte real de dados off-policy — e é justamente uma das que o `A2` existe para
   tolerar. Aqui os atores usam sempre os pesos mais recentes, então o dado é *menos*
   off-policy que no paper, e o `κ` do Soft Watkins tem menos trabalho a fazer.
   `lambda_medio` no registro é a medida disso: é a Figura 5 do paper, e um valor perto de 1
   aqui significa "quase nada foi cortado", não "o corte funciona".

2. **Capacidade reduzida de 1024 para 192**, nas cabeças e na LSTM — o paper as mantém
   iguais e a razão entre elas é preservada. Com 1024 a rede sozinha passaria de 20 M de
   parâmetros num benchmark cujo maior modelo tem 3,7 M. O mesmo vale para a capacidade da
   memória: o paper guarda `2×10⁵` trajetórias, aqui são 2.000 passos por ambiente, que é o
   que cabe na RAM de uma sessão gratuita.

3. **As sequências atravessam fronteira de episódio**, com o `first` zerando a memória ali
   (§2), e a memória episódica só paga depois de `k` vizinhos (§6). As duas são consequência
   direta do episódio de ~15 passos. A memória episódica também é um **anel de 512**, onde
   o NGU não a limita: um estado revisitado mais de 512 passos depois volta a contar como
   novo. O custo do k-NN é linear na capacidade e ele roda a cada passo de cada episódio,
   inclusive nos 1.000 do protocolo.

   O **período da rede-alvo** entra aqui pelo mesmo tipo de razão. Ele não está na Tabela 2;
   copiar o 400 do R2D2 seria copiar o número errado, porque lá são 0,1% dos passos do
   learner e aqui o orçamento do contrato compra ~2.930 atualizações — 400 seriam 14% do
   treino. O padrão é 100, ~3%, e `confianca_frac` no registro é o instrumento que diz se a
   escolha foi razoável.

4. **O orçamento de passos de gradiente.** O contrato dá 5 M passos de ambiente; o paper
   treina **250 M** (1 G quadros com repetição 4×). A `SPI` converte passos de ambiente em
   atualizações, e a mesma SPI 6 compra ~293 mil atualizações lá e ~5.860 aqui — a razão
   dos orçamentos, 50×. Os hiperparâmetros da Tabela 2 (`lr`, `η_eval = 0,995`, `C_KL`, a
   largura da região de confiança) foram sintonizados no regime de 293 mil.

   Este desvio **não estava declarado** até a autópsia do §8, e é o único da lista que não
   foi uma escolha: ele cai do contrato. Ele também é o único que tem botão — subir a `SPI`
   custa computação e não passos de ambiente, que é o eixo que o contrato iguala. A
   Figura 15 do paper mede SPI 10 como melhor em eficiência de amostra e pior em tempo de
   parede; num benchmark que não mede tempo de parede, 10 é defensável e ganha marca
   própria (`+spi10`).

5. **As features não-visuais são guardadas no replay, não recalculadas.** O Apêndice D diz
   que o replay guarda `(r^e, r^NGU, x, a)`; as outras features teriam que ser recalculadas
   pelo learner. Duas razões para guardar: as redes de RND e de predição de ação **treinam
   junto**, então recalcular daria uma entrada que passo nenhum do treino de fato teve; e a
   componente episódica não é recalculável de forma alguma — ela depende da memória do
   episódio no instante em que a ação foi tomada. Custa 39 floats por passo.

---

## 8. A autópsia das três primeiras execuções

`meme/nfnet_small` seeds 0, 1 e 2, 7–8 de setembro de 2026, assinatura `36a5009cf099efc5`,
5 M passos cada, ~65 min de parede cada.

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `last` | 12,84 | 12,93 | 12,16 |
| `best` | 12,84 | 13,69 | 12,42 |
| `fim_fome` | 95,5% | 87,8% | 99,5% |
| `win_rate` | 0,0% | 0,0% | 0,0% |
| atualizações | 2.904 | 2.904 | 2.904 |

O §5 previu o modo de falha e **errou o mecanismo**. A previsão era "o `ε` de 10⁻⁴ deixa a
política determinística, ela entra em ciclo e morre de fome" — o atrator do `π2` do LBC. Os
dados dizem outra coisa.

### 8.1 Não houve atrator: a fome já estava lá

`bloco_frac_fome` no **primeiro** ponto gravado (passo 56 k, logo depois do warmup) vale
0,972 / 0,984 / 0,976, com `bloco_train_score_mean` de 0,68 / 0,69 / 0,51. A cobra morria de
fome com meio ponto de score, antes de qualquer política ter se formado. E ao longo do
treino a fome **cai**, cedendo lugar à colisão: médias por terço 0,985 → 0,952 → 0,906 na
seed 0. Nenhuma das três cruza 50% em ponto nenhum, para baixo ou para cima.

Um atrator é uma bacia em que o treino cai. Isto é um regime constante desde o começo.

### 8.2 O teto é eficiência de rota, e a fome é a aritmética disso

`bloco_passos_por_episodio / bloco_train_score_mean` é passos por comida. Ele **melhora 5
vezes**: 192 → 37 (seed 0), 194 → 36 (seed 1), 241 → 44 (seed 2). O episódio ficou 3,3 vezes
mais longo porque a cobra come mais, não porque circula sem comer.

Mas 37 passos por comida contra um ótimo de 5 a 7 é o teto. O limite de inanição é
`starve_base + 2·comprimento` = 100 + 2·L; com score 12–13 e L ≈ 14–15 o orçamento é ~130
passos. A 37 passos por comida sobram ~3,5 comidas de margem, e o episódio termina quando um
único trecho de busca azara e estoura os 130. **Score 12–13 é exatamente onde 37 passos por
comida encontra `100 + 2·L`.** O agente não está com falta de vontade de comer; está com
falta de rota.

Corolário desagradável: a penalidade de fome é −0,5 contra +1,0 por comida. Ela é metade de
uma comida, e chega no fim — barata demais para deslocar a política.

### 8.3 A suspeita principal: `γ_max = 0,9997` num episódio de 400 passos

As eqs. 9 e 10 amarram `β` e `γ` em direções **opostas**: `β` sobe com o índice e `γ` desce.
O membro 0, que `indice_alvo` escolhe por ser o único puramente extrínseco, é por
construção o de horizonte mais longo.

| j | `β_j` | `γ_j` | horizonte `1/(1−γ)` |
|---|---|---|---|
| 0 | 0,00000 | 0,999700 | 3.333 |
| 7 | 0,05000 | 0,997427 | 389 |
| 15 | 0,10000 | 0,970000 | 33 |

Comer daqui a 10 passos vale `γ¹⁰ = 0,9970`; daqui a 40, `γ⁴⁰ = 0,9880`. **0,9% de
diferença.** Com o `γ = 0,995` do SOAP a mesma comparação dá 0,951 contra 0,819 — 13%. O
gradiente a favor de eficiência de rota é **~14 vezes mais fraco** no membro que a arena
mede.

No Atari `γ = 0,9997` é certo: os episódios têm dezenas de milhares de passos. Aqui o
horizonte é oito vezes o episódio inteiro, e o valor mal distingue "comer agora" de "comer
daqui a meia partida". Nenhum outro agente do repositório passa de `γ = 0,995`.

Não dá para pegar um braço puramente extrínseco **e** míope: a família não tem esse ponto.
`GAMMA_MAX` no notebook é o botão, e mexer nele marca a variante (`+gmax0.995`).

### 8.4 O erro de unidade do `Replay Ratio` — as três execuções rodaram a SPI 3

A Tabela 2 chama o campo pelo nome completo: **samples per insert**, e as duas unidades são
**sequências**. `SequenciaPriorizada.add` registra uma janela por ambiente a cada
`replay_period` passos, então um bloco insere `num_envs` sequências; cada atualização
amostra `batch_size`. Logo `SPI = train_steps·batch_size/num_envs`.

A conta anterior dividia por `batch_size · trace_length`, contando **transições** dos dois
lados. Parece a mesma razão e não é: as janelas se sobrepõem (`trace_length` 160,
`replay_period` 80), cada transição entra em duas, e a razão em transições sai
`trace_length/replay_period = 2` vezes maior que a razão em sequências. Com
`replay_ratio = 6,0` aquela conta dava `train_steps = 3` — **SPI 3**, que é precisamente o
braço que a Figura 15 do paper usa como o ruim contra o 6.

Corrigido, `train_steps = 6` e o orçamento compra ~5.860 atualizações no lugar de 2.904.
`tests/test_meme.py::test_o_replay_ratio_e_amostras_por_insercao_em_sequencias` tranca a
definição, e um segundo teste tranca a propriedade que a conta antiga violava: trocar
`trace_length` **não** pode mudar a taxa de reuso.

### 8.5 O orçamento de gradiente é um desvio, e não estava declarado

Mesmo corrigido, o MEME é o agente do repositório com menos passos de gradiente:

| | atualizações em 5 M passos | score |
|---|---|---|
| A2C | 611 | 55,5 |
| **MEME (setembro, SPI 3)** | **2.904** | **12,8** |
| MEME (SPI 6) | ~5.860 | ? |
| LBC | 3.524 | 38,8 |
| Rainbow | 19.454 | 49,2 |
| SOAP | 36.458 | 85,6 |
| PPO | 38.152 | 82,3 |

O paper treina **250 M passos de agente** (1 G quadros com repetição 4×). A SPI 6, isso são
~293 mil atualizações — 50 vezes o que o contrato compra, que é exatamente a razão dos
orçamentos. Os hiperparâmetros da Tabela 2 — `lr`, `η_eval = 0,995`, `C_KL`, a região de
confiança — foram sintonizados nesse regime.

**A honestidade exige o contraponto:** o A2C faz 55 pontos com 611 atualizações. Contagem de
atualizações sozinha não explica o buraco, e tratá-la como a causa seria trocar uma hipótese
por outra sem medir. O que ela explica é a forma da curva: as três avaliações finais ainda
subiam a +2,9 / +5,8 / +2,1 pontos por milhão de passos quando o orçamento acabou, e o
`melhor` caiu no último ou penúltimo eval em duas das três sementes. **As três curvas foram
cortadas no meio de uma subida.**

Subir a `SPI` custa **computação**, não passos de ambiente — e o contrato iguala passos de
ambiente. A Figura 15 mede 10 como melhor em eficiência de amostra e pior em tempo de
parede; num benchmark que não mede tempo de parede, 10 é defensável. `SPI` no notebook é o
botão, e marca a variante (`+spi10`).

### 8.6 Três dos sete consertos terminam inertes

| diagnóstico | o que mede | terminou em |
|---|---|---|
| `confianca_frac` | fração que **entra** na perda (`A1`) | 0,9986 / 0,9943 / 0,9950 |
| `kl_frac` | fração que passa na restrição de KL (`D`) | 0,975 / 0,993 / 0,999 |
| `lambda_medio` | quanto do traço sobrevive (`A2`) | 0,909 / 0,922 / 0,919 |

O comentário do próprio `alvo_periodo` descreve o modo de falha: *"alvo novo demais: a
diferença some, nada é mascarado, e o `A1` deixa de estabilizar"*. É o que aconteceu, a
partir de 3,2 M / 3,4 M / 4,8 M de passos, permanentemente.

E há um contra-argumento dentro da própria observação, que é o motivo de `alvo_periodo` não
ser o primeiro botão a mexer: entre 107 k e 210 k a região **estava** apertada
(`confianca_frac` 0,34–0,39 nas três sementes, com timing quase idêntico) e o score
**caiu** — 0,68 → 0,46 na seed 0, com `kl_media` batendo em 1,13 contra `kl_max = 0,5`.
Freio apertado não estava ajudando naquele regime.

### 8.7 O bandit não controla nada, e quatro dos seus diagnósticos são constantes

`distribuicao()` é ε-gulosa com `bandit_epsilon = 0,5` **fixo, sem decaimento** — o que o
Agent57 faz. A consequência é que a forma da distribuição é imposta pelo hiperparâmetro:

* `mab_p_top` ≡ 0,53125 (`= 0,5 + 0,5/16`), um único valor nos 97 pontos das três sementes;
* `mab_entropia` ≡ 1,9606 nats, contra `mab_entropia_max` = ln 16 = 2,7726;
* `mab_sinal_ruido` ≡ 1,0; `mab_bracos_visitados` ≡ 16.

Quatro métricas de saúde com zero bits. Ler entropia 1,96 como "o bandit está explorando de
forma saudável" é ler um hiperparâmetro.
`test_as_metricas_constantes_do_bandit_estao_documentadas` tranca a constância para que
ninguém volte a lê-las como sinal.

O que sobra de informativo — `mab_braco_top` e `mab_valor_top` — diz que o bandit **não**
prende: 50 / 40 / 41 trocas em 96 transições. Mas as três sementes vão para lados opostos
da família (modas nos braços 0, 12 e 2; `β` médio no último terço de 0,028 / 0,084 / 0,001,
**70 vezes** de dispersão) com scores dentro de 0,8 ponto. O braço escolhido não prediz o
resultado. E, de todo modo, metade dos ambientes recebe braço uniforme até o último passo, e
a arena mede o membro 0, que o bandit não escolhe.

Daí `beta_top` e `gamma_top` entrarem na curva: um índice não mostra que duas sementes
divergiram; `β` e `γ` mostram.

### 8.8 O que não era mensurável, e agora é

Três perguntas desta autópsia não tinham resposta nos registros, e as respostas acima saíram
de razões entre médias ou de leitura do fonte. A partir desta versão:

* **`passos_por_comida` e `passos_por_comida_p95`** — a variável causal do §8.2, medida
  direto em vez de inferida de duas médias. O p95 existe porque a morte por fome é evento de
  cauda;
* **`r_rnd` e `r_episodica`** — as duas componentes que `componentes_ngu` já calculava e o
  log jogava fora. Sem elas não se distingue a memória episódica saturando no `knn_sim_max`
  (os valores observados de 6–8 sugerem exatamente isso) do preditor de RND convergindo;
* **`beta_top` e `gamma_top`** — o que o bandit está de fato pedindo, em unidades da família.

`eval_fim_fome` por checkpoint passou a ser gravado pelo `AgentBase` entre as execuções de
setembro e agora, então a série de terminação da **política avaliada** — que não existia,
e sem a qual toda a fome auditável era de rollout `ε`-guloso de 16 braços — vem junto.

### 8.9 A ordem de ataque

1. **A correção da SPI já está aplicada** e não é ajuste, é conserto de unidade. As três
   execuções de setembro ficam incomparáveis com as novas, e por isso foram declaradas
   `comparable=False` com o motivo escrito, no **próprio endereço** — é o que a
   `docs/PROCEDENCIA.md` §caso 4 exige, e é o que impede a seed 0 nova de dividir uma linha
   da arena com as seeds 1 e 2 velhas enquanto as três não forem refeitas. Refaça as três,
   no mesmo endereço, e rode `python -m snakeai.arena --all` depois: até lá a linha
   `meme · nfnet_small` do `RESULTADOS.md` está velha.
2. **Rode o braço fiel primeiro** (`nfnet_small`, os padrões do notebook). É ele que vai
   para a arena, e é contra ele que os braços de diagnóstico se medem.
3. **`+gmax0.995`** — a hipótese do §8.3, e a de maior alavanca esperada. Um desvio
   declarado, com marca própria na variante.
4. **`+spi10`** — se a curva continuar cortada subindo.
5. **`alvo_periodo` e `epsilon_acao`** por último, com a ressalva do §8.6.

O que **não** vale a pena mexer sem medida nova: `κ`, `η_mistura`, `α_confiança` e a
capacidade. Nada nos registros aponta para eles.
