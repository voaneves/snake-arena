# LBC — trocar exploração agendada por exploração escolhida

Os outros nove algoritmos deste repositório exploram por **regra fixa**. O ε do DQN desce
numa reta, o coeficiente de entropia do PPO desce noutra, o σ da `NoisyDense` encolhe
sozinho conforme a rede fica confiante. Nenhuma dessas regras olha para o resultado: o ε de
0,3 no passo 1 M é 0,3 porque o agendamento diz, e não porque explorar tanto ali esteja
rendendo alguma coisa.

Isso é uma escolha de projeto que o repositório nunca mediu. As três curvas de ablação que
existem hoje — orçamento de gradiente, canal de fome, região de confiança do ACKTR — mexem
em como o agente *aprende*, nunca em como ele *decide o que experimentar*. O LBC (Fan et
al., ICLR 2023) é o algoritmo que faz dessa decisão um problema de otimização, e é por isso
que ele entra na arena.

Este documento registra **o que foi implementado, o que foi desviado do paper e por quê**,
para que a linha do LBC na arena possa ser lida sem que ninguém precise abrir o código.

---

## 1. O que o algoritmo faz

Três peças, na ordem em que atuam num passo de treino.

### 1.1 A população

`N = 3` políticas, cada uma com o seu fator de desconto: **0,99 · 0,995 · 0,999**. Míope,
o do contrato, paciente. Elas compartilham o tronco e diferem nas cabeças — ver §2.1.

Uma política com γ baixo prefere a comida à vista; uma com γ alto aceita rodeios para não
se prender. São comportamentos qualitativamente diferentes sobre o mesmo estado, e é essa
diferença que dá matéria-prima ao espaço de comportamento.

### 1.2 O mapeamento híbrido

O comportamento — a distribuição que **de fato** escolhe as ações — é uma mistura de
Boltzmann sobre a população inteira:

```
μ_ψ(a|s) = Σ_i ω_i · softmax(τ_i · logits_i(s))        ψ = (τ_1..τ_N, ω_1..ω_N)
```

É aqui que o LBC se separa do Agent57. Lá, o meta-controlador escolhia **qual política da
população usar**, e o espaço de comportamento tinha exatamente `N` elementos — para
aumentá-lo era preciso treinar mais políticas, que é caro. Aqui o espaço é contínuo e tem
dimensão `2N`: os `τ` controlam a entropia política a política (τ → 0 é uniforme, τ grande
é guloso) e os `ω` decidem quanto cada política contribui. Com `ω` one-hot e `τ = 1`
recupera-se exatamente o caso Agent57, que passa a ser um ponto dentro do espaço em vez de
ser o espaço todo.

**Detalhe de implementação que não é detalhe:** a máscara de ação é aplicada *depois* de
multiplicar os logits por `τ`. Mascarar antes multiplicaria o `MASK_NEG = −1e9` por `τ`, e
com `τ` pequeno o valor encolhe na direção do zero — uma ação letal voltaria a ter
probabilidade não desprezível. Não levanta exceção nenhuma: a cobra só passa a bater na
parede de vez em quando. `test_the_mixture_never_puts_mass_on_a_lethal_action` trava isso.

### 1.3 A seleção por bandit

Ψ é contínuo e o bandit precisa de braços, então Ψ é discretizado em **regiões**. A palavra
é importante: o braço não é um `ψ`, é um conjunto de `ψ`, e puxar o braço sorteia um `ψ` de
dentro dele. Se o braço fosse um ponto, o espaço de comportamento voltaria a ser finito —
exatamente a limitação que o LBC existe para remover.

A discretização é o produto de dois eixos:

| eixo | valores | o que varia |
|---|---|---|
| faixa de `τ` | 4 intervalos log-uniformes em `[0,25 · 4,0]` | quão determinístico é o comportamento |
| padrão de `ω` | 3 concentrados (um por política) + 1 uniforme | qual política domina a mistura |

São **16 braços**. Um produto cartesiano completo sobre os `2N` eixos daria `4³ × …`, que o
bandit não conseguiria estimar dentro de 5 M passos: com mais braços que episódios por
janela, todo braço fica sem valor estimado e o UCB vira sorteio uniforme caro.

Cada ambiente carrega um braço e um `ψ` próprios, trocados **quando o episódio daquele
ambiente acaba** — nunca no meio. É o que torna a atribuição de crédito exata: o retorno
não descontado do episódio (o score, a métrica do contrato) vai para o braço que esteve no
ar durante o episódio inteiro. Trocar por iteração pareceria mais simples e creditaria o
resultado a um braço que só apareceu no fim; o bandit aprenderia a preferir o comportamento
errado, com curvas saudáveis o tempo todo.

### 1.4 E por isso, V-trace

A mistura `μ` não é nenhuma das políticas que estão sendo treinadas. Os dados são
off-policy **por construção**, e não por acidente: quanto mais o meta-controlador explora,
mais longe `μ` fica de cada `π_i`.

`vtrace()` corrige com pesos de importância `π_i/μ` truncados — `ρ̄ = 1` para o alvo de
valor, `c̄ = 1` para a propagação temporal. Os dois fazem coisas diferentes e confundi-los é
o bug clássico: `ρ̄` decide **para que ponto fixo** o crítico converge; `c̄` decide só a
variância da propagação para trás no tempo.

Há um efeito colateral que interessa ao §2.1 da revisão. Como `μ` está **gravado**, várias
épocas sobre o mesmo rollout continuam corretas à medida que `π_i` se afasta: o orçamento de
gradiente sai do próprio estimador. No PPO, o mesmo orçamento precisa do clipping para ser
comprado. Por isso o LBC roda 4 épocas × 32 minilotes, como o PPO, sem nada parecido com
clipping no código.

---

## 2. Os desvios declarados

Três em relação ao paper, e dois no meta-controlador. Todos por causa do contrato deste
repositório, e nenhum silencioso.

### 2.1 Tronco compartilhado entre as políticas

**Paper:** cada política é um modelo independente (Assumption 1 — mesma estrutura,
parâmetros próprios).
**Aqui:** um tronco, `N` pares de cabeças (política, valor).

O motivo é o contrato. Todos os algoritmos recebem 5 M passos de **ambiente**; três ResNets
separadas triplicariam o custo por passo, e o LBC entraria na arena competindo com o mesmo
orçamento de ambiente e três vezes mais computação. É exatamente a comparação que este
repositório existe para não fazer — a mesma razão pela qual o número do AlphaZero com busca
fica numa coluna à parte.

O que se perde é diversidade de **representação**: as três políticas veem as mesmas
features. O que se mantém — e é o que constrói o espaço de comportamento não-degenerado do
§4.1 — é diversidade de **objetivo**: cada cabeça tem o seu γ, o seu crítico e o seu alvo
V-trace.

Se alguém quiser medir o custo desse desvio, o experimento é direto: três instâncias de
`build_actor_critic_populacao(n_politicas=1)` treinadas em paralelo, com o mesmo `ψ`. Fica
registrado como pergunta aberta, não como algo que já sabemos.

### 2.2 `H` reduzido ao fator de desconto — **desvio revogado**

**Paper:** `h_i = (γ_i, RS_i)` — desconto **e** um método de *reward shaping* por política
(Badia et al., 2020a; no Agent57 são os pesos `β_i` da recompensa intrínseca, pareados com
os `γ_i` à moda do NGU: quem explora tem `β` alto e `γ` baixo).
**Aqui, até a §2.12:** `h_i = γ_i`. **Agora:** `h_i = (γ_i, shaping_i)`, opcional.

O argumento original era que o `VecSnake` aplica o shaping dentro do `step()` e devolve
**uma** recompensa, e que ter um shaping por política exigiria ou mudar a assinatura do
ambiente — fonte única de verdade de dez algoritmos — ou reimplementar o potencial dentro do
agente, que é o erro que a §1.5 da revisão documenta.

**O argumento estava errado, e havia uma terceira porta.** O `step()` agora devolve
`phi_old`, `phi_new` e `shaping_valido` no `info`. A recompensa que ele calcula é
**bit-idêntica** à de antes — é informação a mais, não comportamento diferente —, e com ela
o consumidor monta

    r_i = r_esparsa + coef_i · shaping_valido · (γ_i · phi_new − phi_old)

O ambiente continua dono do potencial, que é a parte que exige saber quando a comida trocou
de lugar; o agente só recombina. Nada é reimplementado, e nenhum outro algoritmo muda.

O eixo é ligado por `LBCConfig.shapings` / `shaping_fracs` e é o que o braço `H_shaping` do
`90_lbc_populacao` mede. O padrão do `10_lbc` continua sendo `H = γ`, para que a comparação
contra a execução anterior permaneça de uma variável só.

Um detalhe que o caminho novo conserta de passagem: no caminho antigo o shaping de **todas**
as políticas usa o γ da avaliada. O potencial só é invariante para a política cujo γ foi
usado, então as outras duas recebiam um shaping levemente enviesado. Com `shapings` ligado,
cada uma usa o seu próprio γ.

### 2.3 Um bandit, não uma população de bandits

**Paper (§4.2):** vários MABs com `c` e granularidade de discretização diferentes,
ensemble, e substituição periódica dos membros para atenuar a não-estacionariedade.
**Aqui:** um `BanditUCB` com janela deslizante.

A janela já trata a não-estacionariedade que importa neste domínio — a política mudando
embaixo do bandit — e a população de bandits acrescenta uma camada de meta-meta-seleção
cujo efeito seria indistinguível do ruído entre sementes num benchmark de três sementes.
Fica como extensão natural, não como dívida escondida.

### 2.4 O valor do braço é normalizado antes do bônus

O score do UCB soma um valor com um bônus de exploração. No Atari os retornos variam por
ordens de grandeza entre jogos, e o paper resolve isso jogo a jogo, pela população de
bandits. Aqui o problema aparece **dentro de uma execução**: no passo 100 mil todo braço
rende ~1 ponto e o bônus domina (seleção quase aleatória); no passo 5 M os bons rendem 80 e
o bônus vira ruído (seleção gulosa). O mesmo `c`, dois regimes opostos, sem ninguém ter
mexido em nada — a exploração do meta-controlador viraria função de quanto o agente já sabe
jogar.

Normalizar os valores para `[0, 1]` pelo mínimo e máximo **entre os braços** deixa `c` com
um significado estável: *quanto de incerteza vale o intervalo inteiro entre o pior e o
melhor braço*. `test_normalization_makes_the_selection_independent_of_the_reward_scale` e o
seu controle fixam as duas metades disso.

### 2.5 A softmax de seleção tem temperatura

Consequência direta de §2.4, e ela precisa ser dita porque é o tipo de coisa que quebra em
silêncio: com os scores comprimidos em `[0, 1]`, uma softmax de temperatura 1 nunca daria a
um braço mais que ~2,7× a probabilidade de outro. O bandit ficaria preso perto do uniforme
**por construção**, e a curva do LBC seria a da ablação de seleção aleatória sem que nada
acusasse. A temperatura padrão é 0,1 — uma diferença de 20% do intervalo entre o pior e o
melhor braço vale ~7× em probabilidade.

### 2.6 Os logits são padronizados antes de escalar por `τ`

No paper, o que entra na softmax de temperatura é `Φ_h = A_h = Q_h − V_h` — uma
**vantagem**, centrada em zero e presa à escala da recompensa. Aqui a rede é um ator-crítico
comum e o que sai da cabeça é um logit livre: um parâmetro sem escala, que cresce sem limite
enquanto a política aprende a preferir uma ação.

A consequência é que `τ` deixa de controlar coisa alguma. Medido diretamente, com três ações
e `τ` percorrendo a faixa inteira `[0,25, 4]`:

| escala dos logits | `τ = 0,25` | `τ = 1` | `τ = 4` |
|---|---|---|---|
| `‖logits‖ ≈ 1` | 1,079 | 0,871 | 0,335 |
| `‖logits‖ ≈ 5` | 0,797 | 0,281 | 0,072 |
| `‖logits‖ ≈ 30` | **0,181** | 0,046 | 0,012 |
| padronizado, qualquer escala | **1,068** | 0,741 | 0,164 |

(entropia da mistura em nats; o máximo com três ações é 1,0986)

Com os logits em escala 30 — que é onde uma política treinada chega — a faixa inteira de `τ`
produz entropia abaixo de 0,19. **O espaço de comportamento `M_{H,Ψ}` degenera num ponto: a
política gulosa.** E aí a cadeia inteira desmonta em silêncio: `μ` vira `π`, a razão `π/μ`
vira 1, o V-trace passa a corrigir nada, e o bandit escolhe entre dezesseis cópias do mesmo
comportamento. Nada disso levanta exceção e nada disso aparece na curva de score.

A correção é padronizar `z` por estado, **sobre as ações válidas**, antes de multiplicar por
`τ` (`logits_padronizados=True`, o padrão). Centrar é fiel ao paper — a vantagem já é
centrada. Normalizar o desvio é o desvio declarado, e é o que devolve ao `τ` a autoridade que
ele tem lá: com `ẑ` de média 0 e desvio 1, `τ = 0,25` deixa a mistura quase uniforme e
`τ = 4` quase gulosa, **independentemente do que a rede fez com a escala dos próprios
logits**.

`logits_padronizados=False` reproduz a degeneração e serve de ablação (variante
`+logits_crus`).

### 2.7 Uma região de confiança do PPO em volta do gradiente do IMPALA

O IMPALA faz **um** passe sobre cada rollout. Este repositório dá a todo agente o mesmo
orçamento de gradiente (`docs/ORCAMENTO_DE_GRADIENTE.md`), o que aqui significa 4 épocas ×
32 minilotes = 128 passos sobre o mesmo lote de 16.384 amostras.

O V-trace autoriza parte disso, e a `§1.4` explica por quê: `μ` está gravado, então o *alvo
de valor* continua correto a cada época. O que ele **não** faz — e o docstring antigo do
módulo afirmava que fazia — é limitar o quanto a política anda. O gradiente `−logπ·Â` não tem
região de confiança nenhuma: aplicá-lo 128 vezes sobre o mesmo lote satura a softmax, e
softmax saturada é **ponto fixo absorvente**, porque ali o gradiente da entropia também é
zero. Não é uma convergência lenta que se resolve esperando; é um buraco.

A correção é o surrogate clipado do PPO por cima:

```
L = − min( r·Â , clip(r, 1−ε, 1+ε)·Â ) ,   r = π_θ(a|s) / π_ref(a|s)
```

com `π_ref` fixada no **início da atualização** (não da época — senão a política poderia
andar 4 × ε sem nada reclamar), mais a parada por KL em `target_kl · 1,5`, idêntica à do PPO.
No primeiro minilote `r = 1`, `min(r·Â, clip(r)·Â) = Â`, e o gradiente é o do IMPALA letra por
letra. O clip só passa a existir depois, quando a política já se afastou do estado em que o
lote foi coletado.

Junto vêm duas coisas menores e do mesmo tipo:

* **vantagem normalizada por política** (`normalizar_vantagem`), por minilote e no eixo do
  lote, mantendo a coluna: cada cabeça tem o seu γ e a sua escala, e misturá-las faria a de
  γ = 0,999 ditar o passo das outras duas. O PPO deste repositório já normalizava; o LBC não.
* **`max_grad_norm = 1,0`** e não 0,5, porque a perda é a **soma** sobre três políticas e a
  norma do gradiente é ~√3 vezes a de uma cabeça. Manter o teto do PPO faria o clip morder em
  toda iteração, e o passo do LBC viraria "direção normalizada, tamanho fixo" — um otimizador
  diferente do que o PPO usa, o que contaminaria a comparação.

`clip_eps = 0` desliga tudo isso e reproduz o gradiente cru (variante `+sem_clip`).

> **Corrigido na §2.16.** A parada por KL era "idêntica à do PPO" inclusive no estimador —
> o k3 `exp(r) − 1 − r` sobre as amostras do lote. No PPO isso é `KL(π_ref ‖ π)` porque as
> amostras vêm de `π_ref`; aqui vêm de `μ`, e o número deixa de significar o que diz. Hoje
> o KL é calculado **exato** sobre as quatro ações, a partir do `logp_all` que já está no
> grafo. Só o estimador mudou: o teto, o `target_kl · 1,5` e a contabilidade por política
> continuam os mesmos.

**O clip do valor fica desligado** (`vf_clip = 0`), e isso foi medido: com `vf_clip = 0,2` a
variância explicada do crítico fica em 0,30 e sem ele sobe para 0,86 no mesmo número de
iterações. É o problema que o módulo do PPO já documenta — um teto absoluto por atualização
impede o crítico de alcançar a escala do retorno — só que aqui morde muito mais, porque o
alvo do PPO é um retorno GAE suavizado e o do LBC é o `vs` do V-trace, com a escala crua do
score. A região de confiança que interessa é a da política.

### 2.8 O coeficiente de entropia é realimentado, não agendado

Nos outros agentes daqui a entropia decai numa reta. Aqui não pode: quem controla a entropia
do *comportamento* é o `τ` escolhido pelo bandit, e um agendamento por cima faria o mesmo
trabalho duas vezes e em desacordo — a reta empurrando para determinístico enquanto o
meta-controlador pede exploração.

Mas constante também não serve, e a `seed0` provou: 0,01 fixo não impediu a política alvo de
saturar. E uma vez saturada, o bônus de entropia não a tira de lá, pelo motivo da §2.7.

A saída é realimentar: o coeficiente **sobe** quando a entropia medida está abaixo de
`ent_alvo` e **desce** quando está acima, por um fator de 1,25 por iteração, preso em
`[1e-4, 0,15]`. É o princípio do `α` automático do SAC — o alvo é a entropia, o coeficiente é
só o preço que se paga por ela. O agendamento continua não existindo; o piso passa a existir.
`ent_alvo = 0,15` é onde o PPO deste repositório termina por conta própria (0,13–0,14): o
alvo não força exploração extra, só proíbe o colapso. `ent_alvo=None` volta ao fixo.

### 2.9 O bandit precisa de evidência antes de decidir

A normalização da §2.4 é cega à incerteza: ela estica a distância entre o pior e o melhor
braço para o intervalo inteiro `[0, 1]` **sempre**, inclusive quando essa distância é menor
que o próprio erro amostral. No começo do treino, com todos os braços rendendo ~0,02 ponto, o
que separa o "melhor" do "pior" é ruído puro — e a normalização o promove a sinal de amplitude
máxima, que a temperatura de 0,1 da §2.5 então transforma em quase-`argmax`.

Três correções, todas na mesma direção:

* **piso de ruído no denominador** — a escala da normalização nunca encolhe abaixo de ~2
  erros padrão combinados. Enquanto os braços não se separarem mais do que isso, os valores
  normalizados ficam pequenos e o bônus do UCB domina;
* **mínimo de puxadas** (`mab_min_puxadas = 8`) antes de um braço ter valor estimado — abaixo
  disso ele entra como não-visitado (otimista), e não com a média de duas amostras;
* **piso uniforme** (`mab_piso_uniforme = 0,1`) na distribuição de seleção, e temperatura
  0,25 em vez de 0,1. Com 512 ambientes escolhendo ao mesmo tempo, sem piso o bandit consegue
  colocar todos no mesmo braço e deixar de receber dado sobre os outros quinze.

Medido num bandit de 16 braços **indistinguíveis** (mesma média, só ruído), 4.000 puxadas:

| | `p_top` | entropia da seleção (máx. 2,77) |
|---|---|---|
| antes | 0,45 | 1,48 |
| depois | 0,32 | **2,23** |

E num bandit em que o braço 3 é de fato melhor, os dois o encontram (`top = 3`), com o novo
mantendo 30% da massa fora dele para continuar medindo os outros.

O novo campo `mab_sinal_ruido` no registro é a diferença entre o melhor e o pior braço em
unidades de erro padrão: abaixo de ~2 o bandit **não tem** evidência para separar braço
nenhum, e `mab_entropia` baixa junto com ele é a assinatura de um meta-controlador travado em
ruído.

---

## 2.10 A autópsia da primeira execução

A `seed0` com os padrões antigos terminou em **0,57 ponto** contra 81,5 do PPO, com 100% dos
episódios terminando por fome — a cobra andando em círculo. Não foi ajuste fino: foram os três
defeitos acima, e eles se reforçam.

| passo | `train_score` | `ent` | `entropia_comportamento` | `razao_media` | `mab_p_top` | `pg` |
|---|---|---|---|---|---|---|
| 147 k | 15,1 | 0,119 | 0,129 | 0,74 | 0,28 | −0,60 |
| 475 k | 12,9 | 0,010 | 0,141 | 0,86 | 0,66 | −0,09 |
| **540 k** | 2,4 | **5e-6** | **6e-4** | **1,00** | 0,28 | −5e-7 |
| 800 k | 0,02 | 3e-9 | 3e-4 | 1,00 | **0,999** | 6e-10 |
| 1,5 M | 0,01 | 1e-9 | 4e-4 | 1,00 | 0,17 | **0** |
| 3,26 M | 13,4 | 0,026 | 0,073 | 0,60 | 0,85 | −0,39 |
| 5,0 M | 0,53 | 3e-4 | 4e-3 | 1,00 | 0,76 | −9e-6 |

A leitura, linha a linha: entre 147 k e 475 k o algoritmo **estava funcionando**. Em 540 k a
entropia da política alvo cai seis ordens de grandeza e `pg` vai junto — a softmax saturou, e
com ela o gradiente da entropia. A execução fica **2,3 M de passos morta**, com score 0,01, e
`razao_media = 1,0000` o tempo todo: `μ` é `π`, o V-trace não corrige nada, e o bandit escolhe
entre dezesseis cópias do mesmo comportamento greedy — em 800 k com 99,9% da massa num braço
só, sobre evidência que não existia.

O que sai disso e vale para além deste algoritmo: **a curva de score não detecta nenhum dos
três defeitos.** O que detecta é `entropia_comportamento` (§2.6), `ent` junto com `pg` (§2.7)
e `mab_sinal_ruido` junto com `mab_entropia` (§2.9). Estão todos na tabela da §4 agora.

**Onde ela está.** `runs/lbc/resnet_small_antes_das_correcoes/seed0`, com `comparable=False`
e o caveat inteiro gravado no `history.json` — o mesmo tratamento de `dqn/base_antigo` e de
`acktr/resnet_small_regua_antiga`. A execução não é apagada porque a autópsia acima só é
verificável com a curva na mão; e não fica em `runs/lbc/resnet_small/` porque `load_all`
agrupa por `(algo, variant, seed)` e aquele endereço pertence ao braço oficial, que ainda não
foi medido. Enquanto for a única execução do LBC, **o algoritmo não tem linha na arena** — o
que a tabela mostra é a ausência, e não um 0,57 com o nome do LBC em cima.

### 2.11 O `lr` é 1e-4, e isso é sobre orçamento de gradiente

A execução seguinte às correções da §2.6–§2.9 subiu de 0,57 para **38,8** — e terminou
**subtreinada**: `melhor == final` no último passo, com a curva ainda subindo. A causa não
está em nenhuma das peças do algoritmo. Está numa linha do `meta`:

| | atualizações de gradiente | iterações | tempo de parede |
|---|---|---|---|
| PPO | **38.374** | 305 | 2.689 s |
| LBC | **3.524** | 305 | 581 s |

**9,2% do orçamento.** O contrato deste repositório iguala duas coisas entre os agentes: 5 M
passos de ambiente e 4 épocas × 32 minilotes = 128 passos de gradiente por rollout
(`docs/ORCAMENTO_DE_GRADIENTE.md`). O LBC cumpriu o primeiro e gastou um doze avos do
segundo. Ele não aprendeu devagar — ele aprendeu **pouco**, e o tempo de parede 4,6× menor é
a assinatura disso.

O que aconteceu é que **a parada por KL, projetada como freio de emergência, virou o modo
normal de operação**. No PPO o clip é o freio principal (limita o tamanho do passo sem
interromper) e o `target_kl` é a exceção; medido na bancada, o PPO completa 79 dos 128
minilotes. No LBC a parada dispara no minilote ~8, e o efeito de "passos grandes demais"
aparece invertido, como "passos de menos".

**Por que o KL sobe mais rápido aqui.** Duas causas independentes, isoladas por ablação
(mediana de atualizações por iteração, de 128, mesma bancada para todos):

| | upd/iter |
|---|---|
| PPO | 79 |
| LBC, `n_politicas=1` | 29 |
| LBC, `n_politicas=3` (padrão) | 15 |

* **~2× vem do tronco compartilhado sob uma perda somada.** A soma sobre as políticas é
  deliberada e continua certa para os *parâmetros de cada cabeça* (§ do `_train_step`), mas o
  **tronco** — que é quase toda a rede — recebe a soma, ou seja ~3× o gradiente que o tronco
  do PPO recebe. Somar N perdas multiplica o learning rate efetivo do que é compartilhado
  por ~N.
* **~2,7× vem de os dados serem off-policy.** É o que sobra depois de tirar a população, e é
  intrínseco ao LBC: as ações vieram de `μ`, não de `π`. O `ρ` corrige a *esperança*, mas a
  vantagem vira um produto `ρ · δ` de cauda pesada (`razao_truncada ≈ 0,49` — metade das
  amostras no teto), e depois da normalização são as caudas que mandam no passo. A política
  precisa andar mais para aprender a mesma coisa.

**Por que o conserto é o `lr` e não o `target_kl`.** Os dois recuperam o orçamento, e a
diferença está em *como*:

| | upd/iter | KL medido | leitura |
|---|---|---|---|
| padrão antigo (`lr 3e-4`) | 15 | 0,0177 | freio acionado o tempo todo |
| `target_kl = 0,30` | 128 | **0,0547** | orçamento recuperado **afrouxando o freio** |
| **`lr = 1e-4`** | **125** | **0,0143** | orçamento recuperado **encurtando o passo** |
| PPO (referência) | 79 | 0,0125 | — |

Com `lr = 1e-4` o KL medido fica *abaixo* do teto de 0,03: o freio deixou de ser **acionado**,
em vez de ter sido **removido**. A proteção que impediu o colapso da primeira execução — onde
o KL chegou a 1,01 — continua inteira. Afrouxar o `target_kl` para 0,30 daria o mesmo número
de atualizações desmontando exatamente a peça que consertou a §2.7.

A resposta ao `lr` é um penhasco, não uma rampa: `3e-4 → 15`, `1.5e-4 → 29`, `1e-4 → 125`. O
padrão antigo estava do lado errado da borda, e nada na curva de score dizia isso.

**A lição que passa dos limites deste algoritmo:** um contrato que iguala passos de
*ambiente* entre agentes não iguala passos de *gradiente*, e a diferença é invisível na curva.
Sempre que um agente terminar com `melhor == final` no último passo, o primeiro número a
conferir é `meta.atualizacoes` contra o de um agente que se sabe treinado.

### 2.12 A população não é diversa — é discordante, e o bandit já disse isso

Medido no modelo treinado (`runs/lbc/resnet_small/seed0/modelos/last.keras`), sobre 384
estados visitados pela política avaliada:

| | π0 (γ=0,99) | π1 (γ=0,995, **a avaliada**) | π2 (γ=0,999) |
|---|---|---|---|
| entropia | 0,109 | 0,152 | **0,014** |
| valor médio `V_i` | **7,62** | 11,41 | 10,99 |

| par | `KL(a‖b)` | `KL(b‖a)` | mesma ação de argmax |
|---|---|---|---|
| π0, π1 | 2,47 | 3,18 | 64,6% |
| π1, π2 | 10,90 | 4,49 | 55,5% |
| π0, π2 | **17,91** | 10,38 | **32,8%** |

As três concordam no argmax em **31,8%** dos estados. Com três ações, o acaso dá ~33%.
**π0 e π2 são estatisticamente independentes uma da outra.**

Isso não é o "espaço de comportamento não-degenerado" do §4.1 — é uma população de políticas
que discordam. E discordar não é diversidade útil quando duas das três são *piores*: π0 vale
7,62 contra 11,41 de π1, e π2 está saturada em 0,014 nat de entropia. Não são "míope
competente" e "paciente competente"; são uma cabeça subtreinada e uma cabeça colapsada. Sob
`ω` uniforme, **dois terços do comportamento vêm delas**.

**E o mapeamento híbrido não está criando comportamento novo.** Comparando a mistura uniforme
com "só π1", no mesmo `τ`:

* `KL(mistura ‖ só-π1) = 0,56` nat, entropia 0,648 contra 0,212 — a mistura é mais estocástica;
* mas o **argmax é o mesmo em 95,1% dos estados**.

Ou seja: a mistura não muda *para onde* a cobra vai, só o quanto ela hesita. Isso é ε-greedy
com passos extras — exatamente o que a §1.2 diz que o mapeamento híbrido existe para superar.

**O meta-controlador já tinha chegado a essa conclusão sozinho.** Em 96,1% das iterações o
braço preferido foi o **13**, que decodifica para `τ ∈ [2,00, 4,00] · ω ≈ π1`: temperatura
alta e peso concentrado numa política só. Traduzindo, a parte *learnable* do LBC convergiu
para **"use π1 sozinha, quase gulosa"** — que é o caso degenerado do Agent57 com população
de um, e é literalmente a ablação `n_politicas=1`. O bandit funcionou; a resposta que ele deu
foi que a população não vale o que custa.

Na bancada reduzida a resposta bate: `n_politicas=1` marca 14,5 e empata com o PPO (14,0),
enquanto `n_politicas=3` marca 10,7 — e a população ainda dobra o consumo do orçamento de
gradiente (§2.11: 29 contra 15 atualizações por iteração).

**Por que, e o que fazer.** As duas causas prováveis são os desvios §2.1 e §2.2, e é a
primeira vez que eles têm consequência medida — o §2.2 foi **revogado** por causa disto, e o
`90_lbc_populacao` existe para medir se era ele:

* **tronco compartilhado** — as três cabeças veem as mesmas features, então não podem ser
  *estratégias* diferentes, só leituras diferentes. O que emergiu não foi diversidade de
  estratégia, foi diferença de saturação sobre um tronco só;
* **`H` reduzido a γ** — no paper, `H` inclui *reward shaping* por política, e é ele que faz
  uma política ser genuinamente exploratória em vez de apenas descontar diferente. Com γ como
  único eixo, o que separa as cabeças é sobretudo ruído de treino.

A conclusão honesta é que **deste jeito** a população é custo sem retorno neste domínio. Mas
"deste jeito" carrega peso: a hipótese é que o problema é o **eixo**, não a ideia — três
cabeças que otimizam o *mesmo* objetivo sobre um tronco compartilhado não têm motivo
estrutural para virar estratégias diferentes, e o que as separou foi ruído de treino sob 9%
do orçamento de gradiente (§2.11).

Reduzir a população mede a ausência dela; não conserta a diversidade. Por isso a próxima
medição não é `n_politicas=1` sozinha, e sim o `90_lbc_populacao` inteiro, cujos braços
separam as três explicações possíveis:

A primeira geração de braços deste notebook se chamava `H_shaping`, `H_shaping_pop5` e
`H_shaping_aleatoria`. A `H_shaping` foi rodada, marcou 42,77 e a autópsia dela (§2.13)
reescreveu a lista inteira — os nomes de hoje são os da bala de prata, e é por eles que a
tabela abaixo e o notebook falam. A execução antiga está em
`runs/lbc/resnet_small+H_shaping/seed0`.

| braço | o que ele mede |
|---|---|
| `bala_lr_menor` | **o padrão.** A bala de prata mais a única correção que o ensaio dela pediu: `lr_start` 1e-4 → 7e-5, para as 128 atualizações caberem dentro do KL |
| `bala_de_prata` | as três correções da autópsia juntas, sem o passo menor. É o controle do `bala_lr_menor` |
| `bala_lote_grande` | o outro caminho para o mesmo orçamento: `minibatches` 32 → 8, menos atualizações e mais amostras em cada. Existe para a comparação ser medida, não argumentada |
| `bala_sem_concentracao` | quanto vale o `ω` poder concentrar (`concentracao_omega` de volta a 9) |
| `bala_kl_medio` | quanto vale cobrar o KL de quem o gastou (`kl_por_politica` desligado) |
| `bala_aleatoria` | se o mérito é do espaço ou do bandit (Fig. 5), agora sobre o espaço novo |
| `membro_morto` | a população do `H_shaping` de volta: é o controle que reproduz a π2 que desistiu |
| `pop1` | se a população vale alguma coisa, com qualquer eixo. É o piso |

E dois números novos no registro respondem sem forense de checkpoint:
**`divergencia_populacao`** (KL médio entre as cabeças), **`acordo_argmax`** (fração de
estados em que todas concordam na ação) e **`valor_relativo_pior`** (se as outras cabeças
são competentes ou apenas piores). Estão na tabela da §4.

## 2.13 A autópsia do `H_shaping` — a membro morta

O eixo `RS` devolvido (§2.2) levou de 38,82 para **42,77** (pico 46,46 em 4,5 M). O
diagnóstico da §2.12 estava certo na direção e errado no tamanho, e a razão está numa linha
que o instrumento novo não pegou.

### O que o eixo comprou, e o que ele não comprou

| execução | score | atualizações | `divergencia_populacao` |
|---|---|---|---|
| antes das correções | 0,57 | 39.168 | — |
| `10_lbc` corrigido | 38,82 | 3.524 | (sem instrumento) |
| `H_shaping` | 42,77 | 9.523 | 13,8 |
| **PPO** | **81,51** | **38.374** | — |
| **PPO, orçamento esparso** | **64,56** | **~2.400** | — |

A última linha é a que reordena as prioridades. O PPO com **um quarto** das atualizações do
LBC faz 22 pontos a mais. Em amostras processadas por gradiente — o produto
`atualizações × minilote` — o LBC gasta 4,9 M contra 19,6 M do PPO e 14,7 M do PPO esparso.
O orçamento é handicap real, mas **não é a história toda**: o algoritmo está perdendo por
mérito próprio.

### A membro morta

Medido no modelo treinado, cada cabeça jogando **sozinha e gulosa**:

| | γ | shaping | score sozinha | fome |
|---|---|---|---|---|
| π0 | 0,990 | 1,0 sempre | 31,95 | 0% |
| π1 (a avaliada) | 0,995 | 0,5 → 0 em 25% | 38,33 | 5% |
| **π2** | 0,999 | **0,0** | **2,03** | **99%** |

**π2 aprendeu a andar em círculo**, e isso não é um bug de implementação — é o ótimo do
objetivo que eu lhe dei. Com γ = 0,999 e nenhum sinal denso para achar comida, *não
terminar* vale mais que jogar: a colisão custa −1 **agora**, a fome custa −0,5 daqui a mil
passos, descontado para −0,18. Uma política que nunca encontra recompensa positiva converge
para "sobreviver sem arriscar", e sob `ω` quase uniforme ela assinava **um terço de cada
ação** e um terço do gradiente que o tronco compartilhado recebia.

O erro de desenho foi meu, e vale nomear: no NGU o `β_i` é um bônus **intrínseco de
novidade** — mais `β` significa mais *ajuda* para explorar. Eu tratei o shaping como "ajuda
para explotar" e o removi do membro paciente. Mas aqui o shaping é a **única** coisa que
inicia o aprendizado: sem ele, num tabuleiro 10×10 com limite de fome, a cobra praticamente
nunca encontra comida por acaso a partir da inicialização. Zerar o shaping não fez um membro
exploratório — fez um membro que nunca aprendeu.

**Por que `valor_relativo_pior` não denunciou.** Ele marcava 0,73, um número saudável,
porque `V₂ = 13,28` era o **maior** dos três. E `V` estava certo: circular realmente vale
mais que morrer sob γ = 0,999. O crítico não estava errado; a política é que era inútil. Só
o **retorno não descontado** distingue as duas coisas — e é exatamente o que o bandit já
media, arm a arm, sem que ninguém estivesse olhando. Daí o instrumento novo
`competencia_pior_membro`, que agrupa os valores dos braços pelo padrão de `ω`: o valor do
braço "concentrado em π_i" **é** a competência do membro `i`, medida com episódios que o
treino já jogou, sem um rollout extra.

### Misturar piora, monotonicamente

Comportamento amostrado no modelo treinado, τ = 2,4:

| `ω` | score |
|---|---|
| só π1 (o caso Agent57) | 33,25 |
| π0 + π1 | 31,66 |
| uniforme (o híbrido do §4.1) | 21,98 |
| π1 + π2 | 15,95 |

Nenhuma mistura bate usar π1 sozinha. Em Snake, uma ação errada mata, e um plano que segue
metade de uma política e metade de outra não é nenhum dos dois planos. É a segunda vez que
a evidência aponta para o mesmo lugar, e a terceira vez que o próprio bandit escolhe
"ω ≈ π1" na esmagadora maioria das iterações (96%, 92%).

### O braço mais concentrado que existe ainda mistura 16,7%

O padrão concentrado é uma `Dirichlet(1 + c·e_i)`, cuja média na política escolhida é
`(1 + c)/(P + c)`. Com `c = 9` e `P = 3` isso dá **0,833** — o braço *mais* concentrado do
espaço entrega `ω = (0,083 / 0,833 / 0,083)`. O paper aponta `ω` one-hot como a redução ao
Agent57; aqui esse caso era **inatingível**. Com um membro valendo 2 pontos, 8,3% de peso
sobre ele, ação após ação, é veneno.

Medido no modelo treinado, o comportamento concentrado em π1:

| `concentracao_omega` | `ω` médio | score (τ=2,4) | score (τ=4) |
|---|---|---|---|
| 9 (o atual) | (0,083 / 0,833 / 0,083) | 26,71 | 31,27 |
| 24 | (0,037 / 0,926 / 0,037) | 30,84 | — |
| **49** | (0,019 / 0,962 / 0,019) | **31,62** | **32,77** |
| one-hot exato | (0 / 1 / 0) | 30,29 | — |

Satura perto de `c = 24`; 49 é folga barata.

### Uma hipótese que morreu

O bandit escolhe a faixa de topo de τ (`[2, 4]`) em 92% das iterações, o que parecia teto
de espaço apertando — a mesma patologia do `ω`. **Não é.** Medido no modelo treinado, o
score do comportamento é 31,3 em τ = 4 e **não sobe** em 8, 16 nem 32 (29,6 / 30,6 / 30,3).
`tau_max = 4` está no lugar certo e o bandit está lá porque quer. Fica registrado para que
ninguém gaste uma execução nisso.

### O KL é cobrado de quem o gastou

O freio era a **média** do KL sobre as `P` políticas, e estourá-la abortava a atualização
inteira. Três cabeças com objetivos diferentes sobre um tronco compartilhado se afastam em
ritmos diferentes; a média estoura quando a mais agitada estoura, e a política **avaliada**
— que talvez tenha andado quase nada — perde o passo por causa da vizinha. Uma cabeça
degenerada abortava o treino de todas.

`kl_por_politica` (o padrão agora) dá a cada cabeça o seu próprio limite: quem estoura sai
da perda, quem não estourou continua, e a atualização só termina quando todas pararam.

**O que ele não faz, e é honesto dizer:** como `média ≤ máximo`, parar por política é *mais
estrito* para a cabeça agitada, não mais frouxo. Em bancada isolada ele **reduziu** o total
de atualizações (3.627 contra 4.029) e mesmo assim melhorou o score (11,26 contra 9,61). O
que ele compra não é orçamento bruto — é orçamento **para quem não gastou**.

### Consertar a população é consertar o orçamento

O que amarra tudo: `divergencia_populacao` chegou a 13,8 nats, quase toda produzida pela
membro morta. Objetivos irreconciliáveis num tronco compartilhado significam KL subindo
rápido, freio disparando cedo e treino pela metade. Em bancada reduzida, com a população
competente a divergência cai de 4,9 para 1,3 e as atualizações voltam de 98 para **128 de
128**.

### A bala de prata, e o que cada braço atribui

`90_lbc_populacao`, a configuração da `bala_de_prata` (que o braço padrão `bala_lr_menor` herda inteira, mudando só o `lr`):

| | mudança | evidência |
|---|---|---|
| população competente | `γ=(0,99, 0,995, 0,997)`, `shapings=(1,0, 0,5, 0,35)`, `fracs=(1,0, 0,25, 0,7)` | π2 valia 2,03 |
| `ω` pode concentrar | `concentracao_omega` 9 → 49 | 26,7 → 31,6 |
| KL por política | já é o padrão | 9,61 → 11,26 em bancada |

Os braços `bala_sem_concentracao`, `bala_kl_medio` e `membro_morto` removem uma correção de
cada vez; `bala_aleatoria` é a ablação de seleção da Fig. 5 sobre o espaço novo; `pop1` é o
piso. A tabela de leitura está no resumo do notebook.

**Se `pop1` empatar ou ganhar da `bala_de_prata`**, a resposta do repositório passa a ser
uma afirmação sobre o algoritmo neste domínio, e não sobre esta implementação: *o
mapeamento híbrido precisa que misturar políticas produza comportamento útil, e em Snake
misturar destrói a coerência do plano*. Seria o quarto resultado independente apontando
para lá — as três execuções, as duas medições de mistura, e o bandit escolhendo "só π1"
sozinho, todas as vezes.

## 2.14 O ensaio da bala de prata — a população curou, o orçamento não

O ensaio da `bala_de_prata` na configuração real (30 iterações, ~500 mil passos):

```
 iter  score   upd  pol      kl   klmax    ent  H(mu)    div  acordo   pior   mist
    5   6.33   128    3  0.0149  0.0176  0.706  0.494   0.10   0.643   0.21   1.31
   10  15.10   128    1  0.0245  0.0315  0.379  0.399   0.75   0.436   1.00   1.08
   15  14.70    54    0  0.0253  0.0442  0.257  0.383   1.48   0.369   1.00   1.08
   30  13.58    42    0  0.0421  0.0645  0.155  0.401   3.45   0.326   1.00   0.94
```

**As duas correções principais funcionaram.** `competencia_pior_membro` = 1,00 do passo 10
em diante: nenhuma cabeça morta, contra a π2 do `H_shaping` que valia 2,03 pontos com 99%
de fome. `ganho_da_mistura` fica em torno de 1 — misturar deixou de ser veneno. E a
contabilidade por política dobrou o orçamento, de 25% para **49%**.

**O que não fechou.** 49% ainda é metade, e `politicas_ativas` cai para **zero** já no
passo 15: as três cabeças estouram o próprio KL dentro de toda atualização. O freio
continua sendo quem decide quando o treino para.

### Os dois caminhos, e por que eles não são equivalentes

**(a) passo menor** — `lr_start` 1e-4 → 7e-5, para que as 128 atualizações de minilote 512
caibam dentro do KL.

**(b) lote maior** — `minibatches` 32 → 8: 32 atualizações de minilote 2.048. Parece de
graça, porque **o freio conta atualizações, não amostras**: 32 é menos que as ~62 que ele
já deixava passar, então ele deixaria de morder, e a vazão bateria exatamente a do PPO
(305 × 32 × 2.048 = 20,0 M contra 19,6 M).

O (b) parecia o achado elegante. Não é, e o próprio repositório já tinha a medição:

| | amostras-gradiente | minilote | score |
|---|---|---|---|
| `01_ppo` | 19,6 M | **512** | **81,51** |
| `96_ppo_orcamento_esparso` | 14,7 M | 6.144 | 64,56 |

Mesma ordem de amostras, 17 pontos de diferença, e quem ganha é o **lote pequeno**.
Confirmado em bancada com o LBC, com as amostras-gradiente igualadas em 20,0 M:

| minilote | 128 | 512 | 1.024 |
|---|---|---|---|
| score | **14,56** | 9,16 | 7,19 |

Monotônico. Trocar atualizações por amostras recupera a contabilidade e perde o regime — e
o regime é onde o PPO ganha os 17 pontos.

Por isso o braço padrão é o **(a)**, `bala_lr_menor`. É a mesma resposta que já funcionou
uma vez: em bancada, `lr` 3e-4 dava 15 atualizações por iteração e score 9,23; `lr` 1e-4
dava 125 e 10,70. Passo menor comprou passos. `bala_lote_grande` fica na lista como o (b),
para a comparação existir — e vira a única saída se nem com passo menor as 128 couberem.

**A moeda mudou.** Até aqui o registro comparava `atualizacoes` com as 38.374 do PPO. O
número certo é **amostras-gradiente** (`atualizações × minilote`), e o `96` é a prova: ele
faz 6% das atualizações do `01_ppo` e mesmo assim marca 64,56, porque processa 75% das
amostras. O ensaio passou a reportar os dois.

## 2.15 Os três desvios que nunca foram testados

Seis execuções depois — 0,57 / 38,82 / 42,77 / 24,82 / 61,35 / 28,53 — o quadro é este:
**as duas do meio são a mesma configuração e a mesma semente**, e deram 36,5 pontos de
diferença. Todas as outras caem dentro dessa banda. Nenhum ajuste que fizemos é
distinguível de ruído, e o `RESULTADOS.md` já listava `lbc/...: 1 de 3 — faltam 2`.

Amplitude neste ambiente, para calibrar: PPO denso 3,45, ACKTR 19,11, Rainbow 27,01 —
todas **entre sementes diferentes**. Os 36,5 do LBC são entre duas execuções da **mesma**.

Então paramos de girar botão e fomos atrás do que o paper faz e nós não fazíamos. Eram
três desvios declarados nos §2.1, §2.2 e §2.3, todos escritos com uma justificativa e
nenhum jamais medido.

### H1 — tronco compartilhado (§2.1, a Assumption 1)

O paper trata cada política como um modelo inteiro e independente. A justificativa para não
fazer isso era orçamento: três ResNets triplicam o custo por passo. **O argumento tinha um
furo** — o contrato iguala passos de *ambiente*, não FLOPs, e é o mesmo contrato sob o qual
o AlphaZero e o MuZero gastam dezenas de avaliações de rede por jogada. Mais: a execução
compartilhada gastou 1.073 s contra 2.689 s do PPO. Sobrava folga, não faltava.

Enquanto isso o custo do compartilhamento foi medido: as cabeças divergem até 13,7 nats
brigando pelo mesmo tronco, o KL por atualização sobe, o freio dispara cedo e a execução
termina com metade do orçamento de gradiente. É o suspeito número um, e o único com
evidência medida a favor.

`tronco_compartilhado=False` dá um `keras.Model` por política. Conferido: `salvar`,
`retomar` (saída idêntica) e `export_model` com TFLite validado. **Armadilha registrada:**
o submodelo dá escopo às operações do grafo, não ao `path` das variáveis — com três troncos,
30 dos 81 `path` se repetem. Inofensivo no que o repositório faz, fatal para quem separar
tronco de cabeça com `v.path.startswith(...)`. Use `model.get_layer(f"tronco{i}_...")`.

### H2 — `RS` como shaping em vez de novidade (§2.2)

No paper `h_i = (γ_i, RS_i)` e o `RS` é o bônus **intrínseco** do NGU: novidade. Nós
substituímos pelo coeficiente do shaping potencial, que é a coisa oposta — shaping empurra
*para a comida*, novidade empurra *para o que não foi visto*. A política de "β alto" não
ficava exploratória, ficava **guiada**; a de β zero não ficava exploratória, ficava **cega**,
e foi a π2 que morreu valendo 2,03 pontos com 99% de fome.

`betas` põe o eixo certo: novidade episódica na forma tabular, `1/√(visitas da célula neste
episódio)` — que é o que o k-NN sobre embeddings do NGU aproxima quando o estado é imagem.
Aqui o estado relevante é uma célula de um tabuleiro 10×10 e a contagem é exata.

**E ela é centrada, o que não é cosmético.** O bônus cru não vai a zero: medido no
ambiente, cai de 0,83 no começo do episódio para um **piso de ~0,68**. Com `β = 0,3` isso é
~0,2 por passo; num episódio de 150 passos soma 30 contra as 5–10 maçãs, e a intrínseca
passa a dominar a extrínseca. Pior: um bônus positivo por passo que não termina torna **não
terminar** valioso — é literalmente o mecanismo que matou a π2, e estaríamos *pagando* por
ele. Centrando por média móvel, a ordenação por novidade sobrevive e o componente de
sobrevivência não.

A política avaliada leva `β = 0` — validado por `ValueError` na configuração —, então a
recompensa dela continua bit a bit a do PPO e a comparação da arena segue de pé.

### H3 — um bandit em vez de uma população (§4.2)

Este foi medido em bancada **antes** de gastar GPU, e o resultado é misto — o que é melhor
saber agora:

| cenário | bandit único | conjunto (4) |
|---|---|---|
| **não-estacionário** (o braço bom muda de fase) | 0,673 | 0,676 |
| o mesmo, com a substituição periódica do §4.2 | — | **0,592** |
| **trava**: 3 braços quase empatados, 12 sementes | 11/12 | **12/12** |

A não-estacionariedade — que é a justificativa que o **paper** dá — o conjunto não resolve:
empate. A janela deslizante do `BanditUCB` já a tratava, e **o argumento original do §2.3
sobrevive ao próprio teste**. E a substituição periódica *piora*, porque reciclar um membro
joga fora a evidência dele; entra no código, entra desligada.

O que o conjunto resolve é **trava**, que é a falha que de fato observamos: com braços quase
empatados, um bandit só às vezes fixa no errado e não sai. Foi o que separou 61,35 (fixou em
`ω≈π1`, a avaliada) de 24,82 (fixou em `ω≈π2`).

Uma correção de percurso vale registrar: a primeira versão do conjunto dava aos membros só
`c` diferente, e ficou **mais** concentrada que um bandit só no caso empatado — membros que
veem os mesmos retornos com a mesma janela produzem estimativas idênticas, e clones não
diversificam. O paper pede «different learning rates *and* discretization accuracy»; a
janela é a taxa de aprendizado deste bandit. Com janelas de 128 a 32 pareadas aos `c`, a
discordância passou de 0,000 para 0,095 e o `p_top` no caso empatado caiu de 0,432 para
0,245.

### Como os braços atribuem

`fiel_ao_paper` junta as três; `H1`/`H2`/`H3` isolam uma de cada vez sobre a
`bala_de_prata`. **Todos mantêm `lr_start = 1e-4`**: o `bala_de_ouro` provou que baixar para
3e-5 compra o orçamento cheio (38.429 atualizações) e perde o aprendizado (28,53, curva
ainda subindo devagar no último passo). Se a H1 estiver certa, o orçamento volta sozinho —
sem tronco compartilhado não há conflito de gradiente para inflar o KL.

E a régua continua sendo a da §2.14: **com ±36 pontos de ruído, um braço de uma semente não
prova nada.** Se algum sair da banda [24,8 – 61,4], vale as três sementes; se nenhum sair, a
resposta do repositório é que o LBC não transfere para este domínio, e a linha da arena é
essa, com a variância como manchete.

---

## 2.16 A auditoria das oito execuções — a cobertura, e o enterro do orçamento de gradiente

As §2.11 a §2.15 são o registro de cinco iterações girando botões: `lr`, minilote,
concentração de `ω`, contabilidade do KL, tronco compartilhado, novidade, população de
bandits. Cada uma tinha um argumento honesto e nenhuma moveu a agulha para fora da banda de
ruído. Em vez de girar o sexto botão, paramos e auditamos as **oito execuções de uma vez**,
procurando o que separa as boas das ruins — não o que a teoria diz que deveria separar.

| execução | score | fome | cobertura | atualizações |
|---|---:|---:|---:|---:|
| `conc49_bala_de_prata` | 61,35 | 0,003 | **0,95** | 4.636 |
| `conc100_bala_de_platina` | 43,33 | 0,149 | 0,39 | 4.355 |
| `H_shaping` | 42,77 | 0,104 | **0,92** | 2.470 |
| `resnet_small` (a primeira corrigida) | 38,82 | 0,049 | **0,96** | 938 |
| `bala_de_ouro` | 28,53 | 0,206 | 0,04 | **9.611** |
| `conc49_bala_de_prata_antigo` | 24,82 | 0,652 | 0,23 | 4.205 |
| `fiel_ao_paper` | 1,58 | 0,998 | 0,00 | 3.400 |
| `antes_das_correcoes` | 0,57 | 1,000 | 0,19 | 9.856 |

`fome` é `final.fim_fome`, a fração dos 1.000 episódios de avaliação que terminaram sem
comer. `cobertura` é a fração de iterações em que o braço de topo do bandit tinha `ω`
concentrado na política **avaliada** — reconstruída de `mab_braco_top` com
`braço % len(padrões) == indice_alvo`.

```
r(score, fome)         = −0,94        r(score, cobertura)    = +0,77
r(fome, cobertura)     = −0,73        r(score, atualizações) = −0,40
```

### O que morreu aqui

**A tese do orçamento de gradiente.** Eu a defendi por três iterações (§2.11, §2.14,
`docs/ORCAMENTO_DE_GRADIENTE.md`): o LBC treinava com 9% a 49% das atualizações do PPO
porque o freio de KL disparava cedo, e fechar essa lacuna era o caminho. A correlação medida
é **negativa**. As duas execuções com o maior orçamento da tabela — 9.611 e 9.856 — marcam
28,53 e 0,57. E quem a matou foi o `bala_de_ouro`, que fez exatamente o que a tese pedia:
baixou o `lr` para 3e-5, comprou 9.611 atualizações, e chegou em 28,53 com 4% de cobertura.

Orçamento de gradiente não é irrelevante — é **subordinado**. Mais passos na direção errada
chegam mais longe na direção errada.

### O mecanismo, que já estava escrito

O docstring do `vtrace` diz, desde antes de alguém precisar dele, que `ρ̄` decide o **ponto
fixo** do crítico: com `ρ̄ = 1` ele converge para o valor da política de **comportamento**,
não da alvo. `ρ̄ = 1` foi o valor usado nas **oito** execuções.

Enquanto `μ ≈ π_alvo`, isso dá na mesma. Quando o bandit vai para `ω ≈ π₂`:

1. o crítico de `π_alvo` passa a estimar o valor de **outra política**;
2. `π_alvo` deriva para o atrator de andar em círculo (a mesma morte da `π₂` do
   `H_shaping`, §2.13 — com γ alto e sem sinal denso, não terminar vale mais que jogar);
3. e **nada no alvo de valor sabe que isso é ruim**, porque a punição de fome mora em
   estados que o comportamento nunca visita.

É por isso que o PPO nunca cai nele: sendo *on-policy*, a cobertura é 100% por construção.
E é por isso que a mesma configuração na mesma semente deu 61,35 e 24,82 — não é ruído de
inicialização, é **em que braço o bandit se prendeu**, e a partir daí duas execuções
diferentes.

### O que isso não é

Não é o canal de fome. `docs/CANAL_DE_FOME.md` já mediu a alternativa de dar a fome ao
agente pela observação: PPO 69,73 **com** contra 81,50 **sem**, e `comparable=False` por
mudar o espaço de observação. Aqui não se toca na observação; toca-se em quem gera os dados
e em qual política o crítico estima.

### As duas correções, e por que são independentes

**(A) Piso de cobertura** (`LBCConfig.cobertura_alvo`) — uma fração dos ambientes usa sempre
`ω` concentrado na avaliada. A faixa de `τ` que o bandit escolheu é **mantida**; só o padrão
de `ω` é trocado, porque `τ` já foi medido saturando em 4 (§2.12) e não é onde o problema
está. O meta-controlador segue livre nos outros `1 − cobertura_alvo`.

Isto é um desvio nosso, e vale dizer por quê é honesto: **o paper não avalia uma política
só** — todas as `N` importam, e o comportamento híbrido é o produto. A arena avalia
`π_alvo`, e é ela que entra na tabela. Essa assimetria é **nossa**, não do LBC. Garantir
cobertura do que se mede corrige o nosso protocolo de avaliação, não a escolha do
meta-controlador.

O padrão é 25%, e não mais, porque as quatro execuções boas ficaram entre 92% e 96% de
cobertura **emergente**: o piso não precisa ser alto, precisa **existir**. `cobertura_50`
mede se mais é melhor ou se começa a estrangular o espaço de comportamento.

**(B) `ρ̄` acima de 1** — o parâmetro que literalmente decide se o crítico de `π_alvo` estima
`π_alvo` ou `μ`, e que nunca foi tocado. O preço é variância: `razao_truncada` já marca 0,23
com o teto em 1, ou seja **um quarto das amostras está saturado**, e soltar o teto solta
essa variância dentro do alvo de valor. Medido em bancada, uma iteração, 512 ambientes:

| `ρ̄` | `razao_truncada` | `ev` | `vf` |
|---:|---:|---:|---:|
| 1 | 0,237 | **+0,039** | 0,031 |
| 2 | 0,054 | −0,046 | 0,055 |
| 4 | 0,016 | −0,053 | 0,082 |
| ∞ | 0,000 | −0,057 | **0,246** |

O parâmetro chega ao V-trace — a saturação some como devia. Mas a perda de valor cresce
**oito vezes** de `ρ̄ = 1` para `ρ̄ = ∞`, e a variância explicada, que já é fraca na primeira
iteração, vira negativa. Isto é uma iteração de uma rede não treinada e não prova que o
crítico não se recupera; prova que **o preço existe e é grande**, e é por isso que o padrão
é o (A) e não o (B). `razao_truncada` e `ev` são os números a olhar durante a execução: se
`ev` não subir, a variância ganhou.

As duas atacam o mesmo mecanismo por lados opostos: (A) muda **quem se visita**, (B) muda
**o que o crítico estima**. `cobertura_e_rho` existe para o caso de cada uma sozinha mover
metade da agulha, mas **não é o padrão** — com as duas juntas não há atribuição possível.

### A régua, de novo

Com 36,5 pontos de amplitude na **mesma** configuração e **mesma** semente, **um braço em
três sementes vale mais que três braços em uma semente**. `cobertura_25` nas sementes 0, 1 e
2 antes de qualquer outro braço daqui. Se a mediana das três não sair da banda
[24,8 – 61,4], a cobertura também era ruído, e a linha do LBC na arena é a variância.

### O que a auditoria mudou no instrumento

`fim_fome` sai do `avaliar()` desde sempre e era **descartado** no `rec.log` da avaliação
periódica — sobrevivia só no `final`. A correlação mais forte do repositório (−0,94) só foi
possível porque o número existe no fim; na **curva** ele não existia, e não dava para ver
uma execução *entrar* no atrator de fome, só o cadáver. Agora é `eval_fim_fome`, em todas as
avaliações e para todos os agentes.

E `collect()` passa a logar `cobertura_alvo` — a medida que esta auditoria teve de
reconstruir de fora, a posteriori, a partir de `mab_braco_top`.

### E um terceiro instrumento estava quebrado: o freio de KL

Olhando o `fiel_ao_paper` de perto para explicar o 1,58, apareceu isto:

```
kl mediana = 0,127   p95 = 8,9   máximo = 2,08e5   (kl_max chegou a 6,2e5)
91% das iterações acima do teto de 0,03;  atualizações: 44 de 128 em média
no pico:  kl = 2,08e5   clipfrac = 0,25   razao_media = 1,03   entropia_alvo = 0,059
```

`clipfrac = 0,25` e `razao_media = 1,03` dizem que a política tinha andado **normalmente**.
Um KL de 2×10⁵ ao lado disso não é uma política em fuga — é um **instrumento quebrado**.

O estimador k3 (`exp(r) − 1 − r`, o do PPO) só estima `KL(π_ref ‖ π)` quando as amostras vêm
de `π_ref`. No PPO vêm, porque ele é *on-policy*. **Aqui vêm de `μ`**, a mistura. O que o k3
calcula então pesa cada ação por `μ(a)` em vez de `π_ref(a)`: uma ação que `π_ref` quase
nunca toma mas que `μ` toma direto entra com peso enorme, `log_razao` chega a 13 e
`exp(13) ≈ 4×10⁵`. Com `entropia_alvo = 0,059` — a política já quase determinística — isso
acontece o tempo todo.

**É a mesma assimetria desta seção, um andar acima**: um estimador off-policy usado como se
fosse on-policy. E as consequências são as três que estavam na mesa há cinco iterações:

- o freio disparava em 91% das iterações e comia dois terços do orçamento de gradiente —
  o sintoma que a §2.11 e a §2.14 tentaram consertar pelo `lr` e pelo minilote, tratando o
  ponteiro em vez do medidor;
- `politicas_ativas` caía para zero cedo, e as três cabeças paravam de ser empurradas;
- `kl` e `kl_max` na curva eram ilegíveis, então nenhuma das cinco iterações anteriores
  conseguiu usá-los como evidência.

Aqui não há por que **estimar**: `logp_all` inteiro já está no grafo e a soma sobre as
quatro ações é exata, não-negativa e sem variância nenhuma.

```python
p_ref = tf.where(mask3, tf.exp(logp_all_ref), 0.0)
kl_p  = tf.reduce_mean(tf.reduce_sum(p_ref * (logp_all_ref - logp_all), -1), axis=0)
```

Medido em bancada, os dois estimadores **no mesmo lote**, antes e depois de uma atualização
de verdade (256 ambientes, `resnet_tiny`, entropia empurrada para baixo de propósito com
`ent_coef_max = 0,005`, freio de KL solto para deixar a política andar):

| iteração | `entropia_alvo` | k3 sob `μ` | KL exato | k3 / exato |
|---:|---:|---:|---:|---:|
| 1 | 1,050 | 4,21e−3 | 4,00e−3 | **1,1×** |
| 3 | 0,874 | 1,26e−3 | 1,19e−3 | 1,1× |
| 6 | 0,811 | 4,68e−3 | 5,03e−3 | 0,9× |
| 12 | 0,628 | 8,22e−3 | 4,97e−3 | 1,7× |
| 18 | 0,451 | 1,04e−2 | 2,80e−3 | 3,7× |
| 24 | 0,336 | 1,27e−2 | 3,18e−3 | 4,0× |
| 30 | 0,251 | 1,01e−2 | 2,56e−3 | **3,9×** |

Enquanto a política é larga os dois **concordam** — o k3 é válido ali, e é por isso que o
erro passou cinco iterações sem aparecer. À medida que ela satura, o k3 sobe e o KL de
verdade não: o viés é monótono na saturação, e no `fiel_ao_paper` a `entropia_alvo` terminou
em **0,059**, muito além da borda direita desta tabela.

Esta bancada são 30 iterações de uma rede pequena e o `log_razao` máximo dela mal passa de
1,0 — ela **não** reproduz os 2×10⁵ da execução real, e não é isso que ela pretende. O que
ela mostra é a direção e a causa: o viés existe, é do sinal certo, e cresce exatamente com a
variável que a execução real levou ao extremo.

Isto **não** é o consertar-o-orçamento da §2.11 outra vez, e a diferença importa: lá eu
queria mais atualizações porque achava que mais atualizações era o objetivo, e a auditoria
mostrou `r(score, atualizações) = −0,40`. Aqui o orçamento nem é o alvo — o alvo é que o
número que o freio lê signifique o que ele diz significar. Se as atualizações subirem junto,
é efeito colateral, e a §2.16 já disse que efeito colateral não é evidência.

---

## 2.17 As três sementes do `cobertura_25` — o freio quebrado era estrutural

| semente | score | fome | `cobT` | `cobL` | upd/it | `clipfrac` | `ent_coef` no teto | `H_alvo` fim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seed0 | 16,47 | 0,713 | 0,60 | 0,54 | 124,8 | 0,33 | 70% | 0,091 |
| seed1 | **46,63** | 0,231 | 0,91 | 0,81 | 125,5 | 0,35 | 39% | 0,140 |
| seed2 | 15,89 | 0,775 | 0,04 | 0,51 | 128,0 | 0,43 | 78% | 0,032 |
| — `bala_de_prata`, o controle | **61,35** | 0,003 | 0,95 | — | **60,2** | **0,17** | **3%** | **0,159** |

Mediana 16,5, **abaixo** da banda histórica [24,8 – 61,4]. Pela régua que esta seção mesma
escreveu, isso é um resultado negativo e não uma flutuação.

### Primeiro: o teste não respondeu a pergunta que fazia, e a culpa é minha

Eu embarquei **duas** mudanças no mesmo pacote — o piso de cobertura e a correção do
estimador de KL — e mandei rodar. É exatamente o erro que a §2.16 tinha acabado de proibir,
uma linha antes, no nível do braço; eu o cometi um andar abaixo, no nível do código. Não dá
para atribuir estes 16,5 ao piso de cobertura, e não dá para absolvê-lo.

### O que as três compraram no lugar

Uma comparação **controlada** do orçamento de gradiente, que até aqui era só uma correlação
sobre execuções heterogêneas. A cadeia inteira, com cada elo medido:

```
o KL corrigido para de disparar por engano   →   upd/it: 60 vira 125
→  a política anda longe de onde o lote foi coletado   (clipfrac 0,17 → 0,33–0,43)
→  a entropia desaba PASSANDO do teto da realimentação
   (`ent_coef` pregado em 0,15 por 70–78% das iterações, e `H_alvo` cai abaixo do
    `ent_alvo` de 0,10 assim mesmo — a malha saturou e perdeu)
→  a política avaliada satura   →   atrator de fome   →   o score desaba
```

E, pela primeira vez, o colapso é **visível na curva**, porque `eval_fim_fome` passou a ser
logado (§2.16). A seed0, avaliação por avaliação:

| passo | 0,5 M | 1,5 M | 2,5 M | 3,0 M | 3,5 M | 4,0 M | 5,0 M |
|---|---:|---:|---:|---:|---:|---:|---:|
| score | 24,0 | 39,7 | 40,9 | 32,1 | 18,4 | 15,0 | 16,5 |
| fome | 0,03 | 0,02 | 0,03 | **0,25** | **0,64** | **0,76** | 0,71 |

Pico de 44,8 em 1,8 M, e daí para baixo. **Isto não é undertraining** — é a hipótese que a
§2.11 e a §2.14 perseguiram por três iterações, e ela está morta pela terceira vez. É
*overtraining com colapso*, e ele começa depois do pico.

### A conclusão desconfortável

**O freio quebrado era estrutural.** Ele disparava pelo motivo errado e cortava a
atualização pelo motivo certo. O estimador enviesado da §2.16 era, sem que ninguém tivesse
decidido isso, o único mecanismo segurando o reuso do lote — e a realimentação de entropia,
que deveria ser esse mecanismo, satura o próprio teto e perde.

Consertar o instrumento sem repor a função dele foi o que quebrou as três execuções. A
correção do KL continua certa — um número que dizia 2,08e5 sobre uma política que tinha
andado normalmente não pode ficar no código —, mas ela **não era neutra**, e eu a tratei
como se fosse.

E isso fecha a §2.16 por outro lado: `r(score, atualizações) = −0,40` deixou de ser
correlação entre execuções diferentes e virou comparação controlada. Mais gradiente sobre o
**mesmo** lote é ativamente nocivo aqui, e agora se sabe por onde ele faz o estrago.

### A reposição, e por que ela não é uma concessão

O corte volta como **orçamento declarado**, não como efeito colateral de um estimador
enviesado: `epochs` 4 → 2 dá 64 atualizações de teto, ao lado das 60,2 que a `bala_de_prata`
de fato recebeu. Determinístico, sem estimador e sem malha de controle no meio.

O `docs/ORCAMENTO_DE_GRADIENTE.md` manda **declarar e estreitar** — cada algoritmo recebe o
maior orçamento que a sua definição permite, e o número vai para a tabela. E a linhagem do
LBC é o IMPALA, que faz **um** passe por rollout: as quatro épocas sempre foram o desvio
(§2.7 as justifica pelo contrato de orçamento, não pelo método). Duas épocas são menos
desvio que quatro, não mais.

### Os braços, e o que cada um atribui

| braço | muda | responde |
|---|---|---|
| `cobertura_25_epocas2` (padrão) | `epochs` 4 → 2 | repor o corte conserta o colapso? |
| `cobertura_25_epocas1` | `epochs` → 1 | o eixo é monotônico? (o IMPALA ao pé da letra) |
| `cobertura_25_kl_curto` | `target_kl` → 0,0075 | e se o corte voltar adaptativo, com o número certo? |
| `epocas2_sem_cobertura` | tira o piso | o piso de cobertura vale alguma coisa? |

**O grupo de controle já existe**: as três sementes desta seção, mesma configuração, mesmo
código, 125 upd/it. `cobertura_25_epocas2` muda `epochs` e nada mais — a atribuição que a
rodada anterior não teve, esta tem de graça.

`epocas2_sem_cobertura` é o contrafactual que separa cobertura de épocas de vez, e existe
porque a §2.16 pode estar errada: se ele empatar com o `cobertura_25_epocas2`, o piso não
fez nada e `cobertura` era coincidência de oito pontos. Rodar depois de o padrão fechar as
três sementes, não junto.

E a régua não mudou: **um braço em três sementes**. A seed1 sozinha marcou 46,63 — dentro da
banda — e teria "confirmado" o piso de cobertura se eu tivesse rodado só ela.

---

## 2.18 `epochs` 4 → 2 — duas sementes disseram sim, a terceira disse não

> **Esta seção foi escrita com duas sementes e revisada quando a terceira chegou.** A
> primeira versão dizia "o efeito é +10,9 e +11,0, mesma direção, magnitude praticamente
> idêntica" e tratava a questão como resolvida. A seed2 deu **−0,56**. O texto abaixo é o
> que sobra depois dela; a §2.19 é o que ela ensinou.

Três sementes, pareadas com o controle da §2.17:

| semente | controle (`epochs=4`) | `epocas2` | Δ | pico → final (controle) | pico → final (`epocas2`) |
|---|---:|---:|---:|---:|---:|
| seed0 | 16,47 | **27,33** | **+10,86** | 44,8 → 16,5 (−28,3) | 27,3 → 27,3 (**0,0**) |
| seed1 | 46,63 | **57,67** | **+11,04** | 56,1 → 46,6 (−9,4) | 57,7 → 57,7 (**0,0**) |
| seed2 | 15,89 | 15,34 | **−0,56** | 28,6 → 15,9 (−12,7) | 24,6 → 15,3 (−9,3) |

```
Δ: média +7,12   dp 6,65   t ≈ 1,85 com 3 pares   sinal consistente: NÃO
```

**Não está confirmado.** Pela régua desta investigação, dois acertos e um nulo com dp maior
que metade da média é "promissor", não "estabelecido" — e a mediana subindo de 16,47 para
27,33 não compra o que a média não paga.

O que **é** sólido nas duas que subiram: o colapso desapareceu (melhor checkpoint = último,
curva monótona até 5 M, fome 0,713 → 0,145). Na seed2 não desapareceu: pico 24,6 em 2,3 M e
queda de 9,3 até o fim, com fome 0,852.

| | `clipfrac` | `ent_coef` no teto | `H_alvo` fim | `ev` |
|---|---:|---:|---:|---:|
| controle seed0 | 0,331 | 70% | 0,091 | 0,962 |
| `epocas2` seed0 | 0,339 | 86% | 0,103 | 0,959 |
| controle seed1 | 0,348 | 39% | 0,140 | 0,971 |
| `epocas2` seed1 | 0,255 | 10% | 0,152 | 0,977 |

A cadeia da §2.17 está confirmada de ponta a ponta: cortar o reuso do lote impediu a
saturação, e sem saturação não há atrator de fome. **A tese do orçamento de gradiente da
§2.11 está enterrada com evidência pareada, não com correlação.**

### O número que muda a pergunta

```
atualizações totais:   epocas2 seed0  4.914      epocas2 seed1  4.928
                       bala_de_prata  4.636
```

**O orçamento total ficou igual.** As `epochs=2` gastam 64 atualizações por iteração sem
freio; a `bala_de_prata` gastava 60,2 de um teto de 128 porque o freio quebrado cortava. Duas
rotas, o mesmo lugar.

E com a seed2 na conta, `r(score, atualizações)` sobre as doze execuções caiu para **−0,15**:
o orçamento de gradiente deixou de ser o vilão da §2.11 e passou a ser simplesmente **não a
variável** — nem a favor nem contra. Cinco iterações desta investigação foram gastas nele.

E isso reescreve a pergunta que sobra. O gap para a `bala_de_prata` (57,67 contra 61,35)
**não é mais orçamento**, e também não é cobertura: `cobT` é 0,95 nas duas. O que separa as
duas é uma coisa só:

| | score | fome | colisão |
|---|---:|---:|---:|
| `epocas2` seed1 | 57,67 | **0,218** | 0,782 |
| `bala_de_prata` | 61,35 | **0,003** | 0,997 |

Setenta vezes mais mortes por fome em um score comparável. Parte disso é mecânico e não é
patologia — cobra mais longa sobrevive mais e encosta mais no truncamento —, mas 0,003 mostra
que dá para chegar nesse score morrendo **só** de colisão. O que sobrou para explicar não é
mais o freio nem o meta-controlador: é o `shaping` e o γ da política avaliada.

### As duas que subiram ainda estavam subindo no apito

A seed0 e a seed1 terminam com o melhor checkpoint sendo o último e a curva em subida. Nessas
duas, e só nessas, **"undertrained" é o diagnóstico honesto** — e a forma da curva é que diz
isso, não a contagem de atualizações. A §2.11 e a §2.14 usaram a palavra três vezes olhando
para o número errado. A seed2 continua sendo o caso oposto: ela ainda cai depois do pico.

Isso enfraquece a previsão que eu tinha feito para o `cobertura_25_epocas1`: com o orçamento
total agora empatado com o da melhor execução, cortar para uma época **corta o total pela
metade** (~2,5 mil atualizações), abaixo do ponto que acabou de funcionar. O eixo não é
"menos reuso é sempre melhor" — é "reuso alto satura", e esse limite já foi encontrado. O
`epocas1` passa de teste discriminante a verificação do outro lado do vale, e não é
prioridade.

### O que a seed2 diz, e é o oposto do que eu queria que ela dissesse

A seed2 falha do mesmo jeito nas duas condições, e **não é saturação**:

| | score | `cobT` | `cobL` | fome | `H_fim` | `ec` no teto | `clipfrac` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `epocas2` seed1 | 57,67 | 0,95 | 0,79 | 0,218 | 0,152 | 10% | 0,255 |
| `epocas2` seed0 | 27,33 | 0,92 | 0,67 | 0,145 | 0,103 | 86% | 0,339 |
| `epocas2` seed2 | 15,34 | **0,14** | 0,56 | **0,852** | 0,092 | 86% | 0,340 |

A seed0 e a seed2 têm os indicadores de saturação **idênticos** (`H_fim` 0,103 × 0,092, `ec`
no teto 86% nas duas, `clipfrac` 0,339 × 0,340) e diferem por 12 pontos de score. O que as
separa é `cobT`: 0,92 contra 0,14. Rastreando o braço de topo do bandit por quinto do treino:

```
seed0:  cobT por quinto = 0,60  1,00  1,00  1,00  1,00     (achou π_alvo e ficou)
seed2:  cobT por quinto = 0,13  0,53  0,07  0,00  0,00     (foi para π0 em 2,5 M e nunca voltou)
```

**São duas falhas dissociáveis**, e as `epochs=2` só tocam numa. Saturação: consertada nas
três. Bandit travado no braço errado: intocada, e na seed2 ela domina.

### E o piso de cobertura, na sua forma forte, está refutado

A seed2 tinha `cobL = 0,56` — **mais da metade dos ambientes** se comportando como `π_alvo`,
que é exatamente o que o piso da §2.16 existe para garantir. E ela morreu de fome em 85% dos
episódios, com colapso depois do pico.

O mecanismo da §2.16 dizia que a cobertura do comportamento é o que o crítico precisa. Metade
dos ambientes cobrindo não salvou. E o número que **prevê** o score nas doze execuções não é
o `cobL` que o piso controla — é o `cobT` que ele **não** controla:

```
r(score, fome) = −0,87      Spearman(score, cobT)  = +0,78
r(score, cobT) = +0,76      Spearman(score, H_fim) = +0,71
r(score, upd)  = −0,15      r(score, divergencia_populacao) = −0,35
```

Forçar `ω` em 25% dos ambientes muda `cobL` de forma mecânica e deixa `cobT` livre para
oscilar de 0,04 a 0,95 entre sementes. **A intervenção da §2.16 foi apontada para a variável
errada** — para a que ela conseguia mexer, não para a que prevê.

(E uma tentação que eu conferi antes de escrever: `divergencia_populacao` parecia monótona com
o score nas sete execuções que eu tinha olhado primeiro — 12,3 no melhor, 64,2 no pior. Em
doze, `r = −0,35`. Era padrão em subconjunto, e a `bala_de_platina`, com 43,33 pontos e
divergência 9,53, é o contraexemplo. Não entra como achado.)

### O próximo braço, e ele tem uma previsão registrada de antes

A falha da seed2 é *travar no braço errado*, e a §2.15 já tinha medido isto **em bancada,
antes de qualquer execução**: com três braços quase empatados e 12 sementes, o bandit único
trava no braço errado em **1** delas e o conjunto de quatro em **nenhuma** (11/12 × 12/12).
Foi por isso que o `PopulacaoDeBandits` entrou no código.

Acabamos de observar exatamente esse evento de 1-em-12, e ele custou 42 pontos. O `n_bandits`
nunca rodou por cima do estimador de KL corrigido — a única execução com quatro bandits foi o
`fiel_ao_paper` (1,58), que trazia junto o KL de 2,08e5, os troncos livres e o eixo de
novidade, e é ininterpretável.

Então: `cobertura_25_epocas2_mabs4`. E de novo **o grupo de controle já existe** — as três
sementes desta seção, mesmo código, mesmo `epochs`. O braço muda `n_bandits` e nada mais.

As `epochs=2` ficam, apesar de não confirmadas: nas duas sementes em que a saturação era o
gargalo elas a removeram de forma mecanicamente legível, e na terceira não custaram nada
(−0,56 é ruído). Manter é a aposta menos arriscada; e se a `seed2` continuar em 15 com quatro
bandits, o que cai não é `epochs` — é a tese de que o meta-controlador é salvável neste
domínio.

### E o que fazer se `mabs4` também não mover a seed2

Aí a resposta do repositório é a variância, e ela é publicável: **o LBC neste domínio produz
15 a 62 pontos com a mesma configuração e o mesmo código**, e a causa está localizada em qual
braço um bandit de dezesseis braços fixa nos primeiros 2,5 M de passos. Isso é um resultado
sobre o algoritmo, não uma derrota de engenharia — e é mais honesto que uma linha na arena com
a melhor de oito execuções.

---

## 2.19 A população de bandits — a previsão registrada bateu no alvo exato, e o efeito não é o esperado

A §2.18 fechou com uma previsão feita em bancada **antes** de qualquer execução (§2.15): o
bandit único trava no braço errado em 1 de 12 sementes, o conjunto de quatro em 0 de 12. A
seed2 era o evento de 1-em-12. O `n_bandits = 4` foi apontado exatamente para ela.

**Bateu.** `cobT` por quinto do treino, mesma semente, mesma configuração, só o meta-controlador
mudando:

```
epocas2  seed2:  0,13   0,53   0,07   0,00   0,00     travou em π0 aos 2,5 M, nunca voltou
mabs4    seed2:  0,00   0,07   0,47   0,93   1,00     travou, DESTRAVOU e convergiu para π_alvo
```

A fome dela caiu de **0,852 para 0,274**, e o score de 15,34 para 23,45. O mecanismo previsto
é o mecanismo observado, na semente prevista.

### E ainda assim o resultado pareado não é significativo

| semente | `epocas2` | `mabs4` | Δ |
|---|---:|---:|---:|
| seed0 | 27,33 | **46,16** | **+18,83** |
| seed1 | **57,67** | 52,88 | **−4,79** |
| seed2 | 15,34 | **23,45** | +8,12 |

```
Δ: média +7,39   dp 11,83   t ≈ 1,08 com 3 pares   sinal consistente: NÃO
```

Pela régua, não confirmado. Mas o pareamento é a lente errada para o que este braço faz, e é a
comparação de **grupo** que mostra por quê:

| grupo | sementes | mediana | média | dp | **mínimo** | máximo | `caiu` (pico→final) |
|---|---|---:|---:|---:|---:|---:|---|
| `ep4` (controle da §2.17) | 16,47 / 46,63 / 15,89 | 16,47 | 26,33 | 17,58 | **15,89** | 46,63 | −28,3 / −9,4 / −12,7 |
| `epocas2` | 27,33 / 57,67 / 15,34 | 27,33 | 33,45 | 21,82 | **15,34** | 57,67 | 0,0 / 0,0 / −9,3 |
| `mabs4` | 46,16 / 52,88 / 23,45 | **46,16** | **40,83** | **15,42** | **23,45** | 52,88 | −1,2 / −2,1 / −3,1 |

O piso subiu de 15,3 para 23,5, a mediana de 27,3 para 46,2, o desvio caiu de 21,8 para 15,4 e
o **teto caiu** de 57,7 para 52,9. Essa é a assinatura de uma intervenção de **variância**, não
de desempenho: o conjunto de bandits é seguro, não upside. É exatamente o que a bancada da
§2.15 disse que ele era — "11/12 × 12/12" é uma afirmação sobre o pior caso — e é o que um
teste pareado com três amostras não consegue detectar.

E as três agora terminam sem colapso (`caiu` ≤ 3,1), com `H_fim` 0,146 / 0,147 / 0,129 — as
três acima do `ent_alvo` de 0,10 pela primeira vez — e `ev` 0,976 nas três.

### O efeito não vem da discordância, e isso importa

A hipótese natural era que o conjunto ajudasse por discordar: quatro membros com `c` e janelas
diferentes explorariam braços diferentes. Medido:

```
mab_discordancia:  mediana 0,005   máximo 0,12
```

Praticamente zero. Os quatro membros concordam quase sempre — na prática são quase clones,
apesar da diversidade de janela que a §2.12 introduziu de propósito. O `p_top` também não
separa os grupos (0,27–0,44 no conjunto contra 0,30–0,42 no único).

Então o ganho **não** é diversidade de opinião: é a média de quatro estimativas com janelas de
128 a 32 alisando o UCB o suficiente para ele não se comprometer cedo. O conjunto não descobre
o braço certo mais rápido — ele demora mais para descartar o certo. Na seed2 isso é literal: os
dois primeiros quintos são *piores* que os do bandit único (0,00 e 0,07 contra 0,13 e 0,53), e
os dois últimos são 0,93 e 1,00 contra 0,00 e 0,00.

### O problema com o alvo que estamos perseguindo

Todas as nove execuções desta linha ficam abaixo dos **61,35** da `bala_de_prata`. Mas esse
número é `n = 1`, está no topo exato da banda histórica, e — o que é pior — **veio de outro
código**: ele foi medido com o freio de KL quebrado, que lhe dava 60,2 atualizações por
iteração por acidente.

E o repositório já mediu o que a `bala_de_prata` faz sob o código atual, sem saber: o grupo
`ep4` **é** a `bala_de_prata` mais o piso de cobertura e o KL corrigido, e deu 16,47 / 46,63 /
15,89. Ou seja, boa parte dos 61,35 era o corte acidental do freio — que é justamente o que as
`epochs = 2` repõem de propósito.

Perseguir 61,35 é perseguir uma medição de uma semente feita com um bug. **A referência precisa
do mesmo `n` que o candidato**, e não tem.

### O próximo teste é uma subtração, e é o mais forte que sobrou

O `mabs4` é hoje a melhor configuração medida com três sementes no repositório. Ele carrega três
componentes, e um deles teve a forma forte **refutada** na §2.18: o piso de cobertura, que é
desvio **nosso** em relação ao paper e que não controla a variável que prevê (`cobT`).

Então: `epocas2_mabs4_sem_cobertura`. Se empatar com o `mabs4`, o piso sai — e o resultado fica
ao mesmo tempo mais simples e **mais fiel ao LBC do paper**. Se ficar abaixo, o piso ganhou o
lugar dele com evidência, não com a correlação de oito pontos que o originou.

Subtrair é mais forte que somar: um empate aqui remove código e uma perda aqui justifica código,
e nas duas saídas se aprende algo. O grupo de controle, de novo, já existe — as três sementes
desta seção, mesmo `epochs`, mesmo `n_bandits`.

---

## 3. O que comparar com o quê

| par | o que a diferença mede |
|---|---|
| `10_lbc` × `01_ppo`, mesma semente | trocar exploração agendada por exploração selecionada — a pergunta principal |
| `10_lbc` × `10_lbc` com `selecao="aleatoria"` | quanto a parte *learnable* vale (ablação de seleção, Fig. 5) |
| `10_lbc` × `10_lbc` com `n_politicas=1` | quanto a população vale (ablação "reduzir H", Fig. 5) |

O par principal foi montado para isolar uma coisa só. Mesma rede, mesmo ambiente, mesmo
orçamento de passos, mesmo orçamento de gradiente (4 × 32) e — de propósito — **o mesmo
γ = 0,995 na política avaliada**, que é o `indice_alvo = 1`. Sem esse cuidado, a diferença
entre as curvas incluiria fator de desconto e o número não responderia nada.

As duas ablações são configuração, não código novo: `LBCConfig(selecao="aleatoria")` e
`LBCConfig(n_politicas=1, gammas=(0.995,), indice_alvo=0)`. As duas ganham sufixo próprio
na variante (`+selecao_aleatoria`, `+pop1`), porque `load_all` agrupa por
`(algo, variant, seed)` e identidade repetida vira uma curva só na arena.

---

## 4. O que olhar no log

O LBC tem mais jeitos de falhar em silêncio que os outros agentes daqui, porque ele tem uma
peça — o meta-controlador — que produz curvas plausíveis mesmo quando não está fazendo
nada. Quatro números no registro existem para isso:

| campo | leitura saudável | patologia |
|---|---|---|
| `razao_truncada` | fração não desprezível e não saturada | **0** = `μ` colou nas políticas alvo e o V-trace não corrige nada — o LBC virou um A2C caro. **~1** = a correção está saturada e o gradiente é o de um on-policy enviesado |
| `mab_entropia` | cai ao longo do treino, sem zerar | grudada em `log 16 = 2,77` = o bandit nunca decidiu; a curva deveria coincidir com a da seleção aleatória, e se **não** coincidir há algo errado em outro lugar |
| `omega_entropia` | passeia entre 0 e `log 3` | presa em `log 3` = a mistura nunca concentra e o mapeamento híbrido degenerou no uniforme; presa em 0 = degenerou em política única (o caso Agent57) |
| `tau_medio` | sobe ao longo do treino | plano = o eixo de entropia não está sendo usado |
| `entropia_comportamento` | acima de ~0,2 durante o treino inteiro | abaixo de 1e-3 = o espaço de comportamento degenerou num ponto e o `τ` perdeu autoridade (§2.6). É o primeiro número a olhar |
| `ent` (entropia da política alvo) | acima de `ent_alvo`, ou perto dele | abaixo de 1e-4 = a softmax saturou; junto com `pg → 0` é ponto fixo absorvente e a execução não volta sozinha (§2.7) |
| `kl` | abaixo de `target_kl` (0,03) | acima de 0,1 = a região de confiança não está segurando; acima de 1 é o regime que matou a `seed0` |
| `clipfrac` | 0,05 a 0,25 | perto de 1 = todo minilote está sendo clipado, o passo é grande demais |
| `mab_sinal_ruido` | cresce com o treino | abaixo de ~2 **com `mab_entropia` baixa** = o bandit decidiu sobre ruído (§2.9) |
| `ent_coef` | passeia dentro de `[1e-4, 0,15]` | colado no teto com `ent` abaixo do alvo = o controlador perdeu autoridade e o piso não existe |
| `divergencia_populacao` | acima de zero, sem explodir | 0 = população degenerada, `N` cópias caras da mesma política — o mapeamento híbrido não tem o que misturar (§2.12) |
| `acordo_argmax` | entre ~0,5 e ~0,9 | perto de 1 = degeneração; perto de `1/3` = as cabeças estão resolvendo problemas **diferentes** em vez do mesmo problema de jeitos diferentes |
| `valor_relativo_pior` | perto de 1 | bem abaixo = as outras cabeças não são "diferentes", são piores — e sob `ω` uniforme elas assinam dois terços do comportamento. Só é legível depois que `ev` sobe |
| `competencia_pior_membro` | acima de ~0,5 | **perto de zero é uma membro morta** — uma política que desistiu e ainda assina `1/P` de cada ação (§2.13). `V` não denuncia isso; só o retorno não descontado |
| `ganho_da_mistura` | acima de 1 | abaixo de 1 o mapeamento **híbrido** está custando em vez de render — a hipótese central do §4.1 do paper falhando neste domínio |
| `politicas_ativas` | igual a `n_politicas` | abaixo disso alguma cabeça gasta a região de confiança muito mais rápido que as outras (§2.13) |
| `kl_max` contra `kl` | próximos | muito acima = uma cabeça agitada; antes do `kl_por_politica` era ela quem decidia quando o treino de **todas** parava |
| `novidade_media` | entre ~0,6 e ~0,9, caindo | só com `betas`. Colada em 1,0 é bônus de sobrevivência disfarçado — o piso medido é ~0,68 (§2.15) |
| `mab_discordancia` | lida **junto de** `competencia_pior_membro` | só com `n_bandits > 1`. Zero é **certo** quando um braço é claramente melhor, e é sintoma só com os braços empatados |
| `atualizacoes` / `epochs_done` | perto de 128 e de 4 | **o número mais importante desta tabela.** Uma fração do orçamento (128) é fome de gradiente: a parada por KL virou o modo normal e o agente vai terminar subtreinado, com `melhor == final` no último passo. Confira `meta.atualizacoes` contra o do PPO — não a curva (§2.11) |

`ev` (variância explicada) é lido como nos outros agentes: mede o crítico da política
**avaliada**, não a média da população.

---

## 5. O que ainda não foi medido

Nada nesta seção é afirmação — é a lista do que o repositório ainda não sabe sobre este
algoritmo.

* **Se as correções da §2.6 a §2.9 bastam.** Elas foram validadas em escala reduzida
  (`resnet_tiny`, 64 ambientes, 60–120 iterações): o espaço de comportamento fica vivo
  (`entropia_comportamento` ~0,55 contra 3e-4), o KL fica em 0,02–0,03 contra 0,45–1,01 do
  código antigo, `ev` sobe para 0,86 e o bandit não trava. Isso mostra que os **mecanismos**
  de falha foram fechados; **não** mostra qual score sai de 5 M passos.
* **Se a população vale alguma coisa neste domínio.** A §2.12 mede que, do jeito atual,
  não: as três políticas discordam ao nível do acaso, duas são piores que a avaliada, a
  mistura muda a hesitação e não a direção (95,1% do mesmo argmax), e o próprio bandit
  escolheu "só π1, quase gulosa" em 96% do treino. O que **não** está medido é se isso é
  culpa do domínio ou dos desvios §2.1/§2.2 — a ablação `n_politicas=1` em 5 M passos é a
  próxima medição.
* **Se o LBC ganha do PPO aqui.** Snake 10×10 com máscara de ação é um domínio de
  exploração fácil: o PPO já fecha ~90% dos tabuleiros. O LBC foi feito para jogos de
  Atari com exploração dura, e o resultado honesto pode perfeitamente ser "não compensa
  neste domínio" — que é um resultado, e entra na arena com a nota.
* **Se a parte *learnable* faz diferença.** Se `selecao="ucb"` e `selecao="aleatoria"`
  derem a mesma curva, o mérito estava no espaço de comportamento e não no bandit.
* **Quanto custa o tronco compartilhado** (§2.1).
* **Quanto o eixo de shaping por política valeria** (§2.2).
* **Custo em tempo de parede.** Uma época a mais de forward por atualização (o
  recálculo dos alvos V-trace) mais o custo das `N` cabeças. Não foi perfilado ainda; o
  `tools/perfil_dispositivo.py` é o lugar de fazê-lo.

---

## Referência

Jiajun Fan, Yuzheng Zhuang, Yuecheng Liu, Jianye Hao, Bin Wang, Jiangcheng Zhu, Hao Wang,
Shutao Xia. *Learnable Behavior Control: Breaking Atari Human World Records via
Sample-Efficient Behavior Selection*. ICLR 2023.
[arXiv:2305.05239](https://arxiv.org/abs/2305.05239)

Peças de apoio: V-trace em Espeholt et al., 2018
([arXiv:1802.01561](https://arxiv.org/abs/1802.01561)); UCB com janela deslizante em
Garivier & Moulines, 2008 ([arXiv:0805.3415](https://arxiv.org/abs/0805.3415)); o
antecessor que o LBC generaliza, Agent57, em Badia et al., 2020
([arXiv:2003.13350](https://arxiv.org/abs/2003.13350)).
