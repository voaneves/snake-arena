"""MuZero — a mesma busca, sobre um modelo aprendido.

O contraste com o AlphaZero deste repositório é a razão de ele estar aqui: **o algoritmo de
busca é literalmente o mesmo objeto**, o `MCTS`. Muda só o que a árvore percorre — a
`DinamicaReal` (o `VecSnake`) vira `DinamicaAprendida` (a rede `g`). Toda diferença de
resultado entre os dois é atribuível a isso, e a nada mais.

Vale dizer com todas as letras: **em Snake, o MuZero deveria perder para o AlphaZero.** O
simulador está disponível, é exato e é rápido; trocá-lo por uma aproximação aprendida só
pode piorar a busca. O MuZero existe para domínios onde o simulador *não* está disponível
durante o jogo — e medi-lo aqui é medir quanto custa não ter o simulador. Esse é um número
interessante, e é uma pergunta que o benchmark pode responder justamente por ter os dois
lado a lado, sob o mesmo contrato.

O desenrolar de K passos
------------------------
O treino não olha transições isoladas. Ele parte de uma posição da trajetória, aplica `h`
uma vez, e depois `g` `K` vezes seguindo as ações que foram realmente tomadas. Em cada um
dos `K+1` passos há três perdas:

* **política** ← visitas do MCTS naquele passo,
* **valor** ← retorno de n passos com bootstrap no valor da busca,
* **recompensa** ← a recompensa que o ambiente de fato deu.

A perda de recompensa é a única âncora que liga o estado oculto ao mundo. Sem ela o modelo
pode inventar qualquer dinâmica internamente consistente e a busca vira ficção.

Os consertos que vieram do AlphaZero
------------------------------------
Como o `MCTS` é **o mesmo objeto**, os três defeitos que a primeira execução de 5 M passos
do AlphaZero revelou estavam aqui também, palavra por palavra (§2.27–§2.29 da revisão):

* o PUCT dava `Q = 0` a um filho ainda não visitado. É a convenção do AlphaZero, correta
  onde o valor é uma `tanh` em `[-1, 1]`; aqui a cabeça é linear e o valor aprendido é
  positivo, então o bônus `c_puct·P·√N` só cobre a diferença onde o prior já é alto — a
  busca passa a **confirmar** a rede em vez de discordar dela, que é o oposto de ser um
  operador de melhoria de política. Conserto: `fpu` e `q_normalizado` — este último é,
  ironicamente, a normalização min-max do próprio paper do MuZero (Apêndice B);
* o alvo de valor não é normalizado e domina o tronco compartilhado. Conserto:
  `valor_symlog`, com a busca continuando a ler a escala real;
* a mesma distribuição temperada escolhia a ação **e** virava o alvo de treino. Conserto:
  `temp_alvo` e `temp_passos`.

Mais o orçamento de gradiente, o decaimento de `lr` e o bootstrap do fim da janela. Ao
contrário do AlphaZero, aqui não havia execução de controle a preservar — o MuZero nunca
rodou sob o contrato — então tudo já nasce ligado. Ver `docs/BUSCA_DEGENERADA.md`.

O que a primeira execução mostrou (§2.31)
-----------------------------------------
`unroll5/seed0` terminou em **49,26** com o melhor ponto em **66,05**, oscilando entre 31,7
e 66,0 enquanto o `train_score` — que é o da **busca** — ficava estável em 58–60. O
professor está bom; quem oscila é o aluno. E `perda_pi` sobe no último terço do orçamento
*enquanto o `lr` desce*, o que descarta passo grande demais e aponta para o alvo.

A causa provável é aritmética. `perda_pi` é uma **soma crua** sobre os `K+1` passos: o passo
0, que sai de `f(h(o))` — a observação real, o único caminho que `politica()` usa na
avaliação —, e `K` passos imaginados, que saem de `f(g^k(...))`. Sem peso entre eles, o
passo 0 vale **14,5%** da perda com `unroll=5`, e **11,0%** com `unroll=10`. O pseudocódigo
do paper escala só os passos imaginados por `1/K` (`normaliza_unroll`), o que põe o passo 0
em ~46% qualquer que seja `K`. O repositório já tinha *a outra* escala de gradiente — a de
1/2 no estado oculto, que controla o que chega em `h` — e não esta.

Fica **desligado** por padrão até a medição, com os braços no `92_muzero_ablacoes`.

O config de hoje não é o de nenhuma das duas variantes publicadas
-----------------------------------------------------------------
Este é o segundo achado, e ele explica o subtreino melhor que a aritmética do desenrolar.
O paper descreve **duas** configurações, e elas não se misturam:

===========================  ===================  =========================
                              MuZero (Apêndice G)  MuZero Reanalyse (Ap. H)
===========================  ===================  =========================
amostras de gradiente/estado  0,1                  **2,0**
peso do alvo de valor         1,0                  **0,25**
bootstrap                     `n = 10`             `n = 5`
replay priorizado             `α = β = 1`          idem
busca refeita no alvo         não                  **80% das atualizações**
rede alvo para o valor        não                  **sim**
===========================  ===================  =========================

E o que este repositório roda hoje pega **uma coluna de cada**: `epochs_por_iter = 8` com
`batch_size = 256` dá exatamente as 2,0 amostras por estado do Reanalyse, `coef_valor` é o
0,25 do Reanalyse — e `n_step = 10`, `per = 0`, `reanalise = 0`, sem rede alvo, são a
coluna do MuZero puro. Duas delas nem isso: `per = 0` é uniforme, e o Apêndice G prioriza
com `α = β = 1` em Atari; e o `normaliza_unroll` desligado contraria o "we scale the loss of
each head by 1/K" do próprio Apêndice G.

O Apêndice H é explícito sobre por que os números andam juntos: o reúso subiu de 0,1 para
2,0 *e* "several other hyperparameters were adjusted — primarily to increase sample reuse
and avoid overfitting of the value function". Reúso alto sem alvo fresco é a metade cara do
Reanalyse sem a metade que a justifica: cada amostra é treinada 20× mais que no MuZero puro,
contra um alvo de visitas produzido por uma rede `g` de dezenas de iterações atrás.

Então a pergunta "o MuZero está subtreinando a rede?" tem resposta e ela não é sobre
tamanho de lote: **ele está sobretreinando cada amostra contra um alvo velho.** O conserto
fiel ao paper é escolher uma das duas colunas inteira. A do Reanalyse é a que está mais
perto do que já existe aqui — faltam `n_step = 5`, `per = 1`, `reanalise = 0,8` e a rede
alvo do bootstrap de valor, que é a única peça do Apêndice H sem implementação: `reanalise`
refaz só o alvo de **política** do passo 0, e o alvo de valor `z` continua sendo o retorno
de n passos gravado na coleta. Ver a nota em `reanalise`.

E a busca: ver `docs/BUSCA_DEGENERADA.md`
-----------------------------------------
A seção final daquele documento mede por que a árvore sobre `g` não é operador de melhoria
de política, com o mecanismo: a coleta é mascarada e a árvore não, então `g` é consultado
sobre transições letais que compõem **11,6%** do espaço e **0,063%** da fita de treino.
Nada em `c_puct` ou `num_simulations` toca nisso.

O braço `apendice_h` rodou (`runs/muzero/unroll5_apendice_h/seed0`) e separou as duas
metades do problema de vez:

* **a destilação estava consertável e está consertada.** 49,26 → **69,73** na rede pura,
  `perda_pi` de 3,09 para 0,56, `melhor` igual ao `last`, oscilação zerada. A hipótese do
  §2.31 estava certa;
* **a busca não é.** Com busca 68,09 contra 69,73 sem. Ela troca a ação do prior em
  **0,73%** dos lances, com KL de 0,015 nats, ramificação 1,42 de 3 e `c_puct` inerte de
  1,5 a 12. O Q que a árvore usa tem correlação **0,084** com o Q real, e comprime a
  margem entre morrer e sobreviver de **14,38 para 0,11** — 127×.

E a atribuição, que é o que aponta o conserto: `g` separa as três ações no latente melhor
que a realidade (11,64 contra 7,58). A informação está lá; quem não a lê é a **cabeça
escalar**, que regride para a média de um alvo bimodal e raro — ações letais são 5,7% das
transições, a média condicional é 12,6, e ela prevê 13,13 para a letal. É exatamente o que
o Apêndice F existe para consertar, e o braço `apendice_h_f` o traz com o suporte
dimensionado no espaçamento do paper (249 átomos em `h`, 0,05541 contra os 0,0555 dele).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
import numpy as np
import tensorflow as tf

from ..env.vec_snake import N_ACTIONS, N_CHANNELS, VecSnake
from ..eval import MASK_NEG
from ..nets.muzero import build_dinamica, build_predicao, build_representacao
from ..nets.resnet import PRESETS
from ..search import MCTS, DinamicaAprendida
from .base import AgentBase, BaseConfig

__all__ = ["MuZeroConfig", "MuZero"]


@dataclass
class MuZeroConfig(BaseConfig):
    net: str = "resnet_small"
    num_envs: int = 64
    rollout: int = 16

    num_simulations: int = 24
    c_puct: float = 1.5
    #: α ∝ 1/(ações legais); a heurística do paper calibra em ~10/n, que daria 3,3 para
    #: **3** ações. Com 0,5 o ruído punha mais de 90% da massa numa única ação em 15% dos
    #: lances. Ver `docs/BUSCA_DEGENERADA.md`.
    dirichlet_alpha: float = 1.0
    dirichlet_frac: float = 0.25

    # ------------------------------------------------------------------------------
    # Os três consertos do §2.27–§2.29, herdados do AlphaZero. **O `MCTS` é o mesmo
    # objeto**, então os defeitos eram os mesmos — e o MuZero nunca rodou sob o contrato,
    # então aqui eles já nascem ligados, sem execução de controle para preservar.
    # ------------------------------------------------------------------------------

    #: §2.27 — o Q de um filho ainda não visitado. `"zero"` é a convenção do AlphaZero e
    #: está certa onde o valor é uma `tanh` em `[-1, 1]`; aqui a cabeça é linear e o valor
    #: aprendido é positivo, então o bônus `c_puct·P·√N` só cobre a diferença onde o prior
    #: já é alto — a busca passa a confirmar a rede em vez de discordar dela.
    fpu: str = "pai"
    #: §2.27 — normalização min-max do Q dentro da árvore (MuZero, Apêndice B). Devolve
    #: `c_puct` à escala em que foi calibrado. Irônico que faltasse justamente aqui.
    q_normalizado: bool = True
    #: Empate exato no PUCT: `"ordem"` fica sempre com o primeiro filho do dicionário.
    desempate: str = "aleatorio"

    #: §2.28 — treinar o valor em symlog em vez da escala crua. O alvo é um retorno
    #: descontado não normalizado que cresce com o agente; a busca continua recebendo o
    #: valor na escala **real**, porque o backup soma `recompensa + γ·valor`.
    valor_symlog: bool = True

    #: §2.29 — temperatura por lance do episódio e alvo de política sem temperar. Ver as
    #: notas homônimas em `alphazero.py`.
    #:
    #: **Atenção ao qual dos dois agendamentos do paper isto é** (§2.34). O Apêndice D
    #: descreve dois: nos jogos de tabuleiro, τ = 1 nos primeiros `k` lances e frio
    #: depois; em **Atari** — *"a variation of this scheme"* — as ações são amostradas da
    #: contagem de visitas *"throughout the duration of each game, instead of just the
    #: first k moves"*, com τ decaindo por **passo de treino** (1,0 na primeira metade,
    #: 0,5 no terceiro quarto, 0,25 no último). `temp_passos` é o primeiro. Snake tem
    #: episódios de ~1.200 lances, então ele deixa 97,5% de cada episódio em τ = 0,25
    #: desde a primeira iteração — muito menos exploração do que o paper faria em Atari,
    #: num jogo de recompensa esparsa. `temp_esquema` traz o segundo.
    temp_passos: int = 30
    temp_alvo: float = 1.0
    #: Fecha o último passo da janela de coleta, que hoje teria alvo sem bootstrap.
    bootstrap_fim_janela: bool = True

    #: Escala os `K` passos imaginados por `1/K`, deixando o passo 0 inteiro — é o
    #: `scale_gradient(loss, 1/K)` do pseudocódigo do paper. **Desligado é a soma crua**,
    #: e a soma crua tem uma consequência que não é óbvia: as perdas são somas sobre
    #: `K+1` termos sem peso, então a fatia do passo 0 — o único que a métrica oficial
    #: mede, porque `politica()` age sobre a observação real — vale **14,5%** da perda de
    #: política com `unroll=5` e **11,0%** com `unroll=10`. Ligado, ela fica em ~46%
    #: qualquer que seja `K`. Medido em `tools/diag_unroll.py`.
    #:
    #: Ou seja: aumentar o desenrolar sem isto **dilui** justamente o termo que decide o
    #: número do contrato.
    #:
    #: O Apêndice G do paper é explícito em ter **duas** escalas de gradiente: "we scale
    #: the loss of each head by 1/K" e "we scale the gradient at the start of the dynamics
    #: function by 1/2". O repositório tinha a segunda e não a primeira. Vale notar que a
    #: leitura literal da prosa — escalar *todos* os `K+1` termos por `1/K` — não mudaria
    #: nada aqui: sob Adam, dividir a perda inteira por uma constante é quase um no-op (o
    #: segundo momento normaliza), sobrando só um `clipnorm` que morde menos. O que muda a
    #: **fatia** do passo 0 é deixá-lo fora da escala, que é o que o pseudocódigo publicado
    #: faz. Ver §2.31.
    normaliza_unroll: bool = False

    gamma: float = 0.997
    #: 10 é o valor do MuZero **puro** (Apêndice G, Atari). O Apêndice H o baixa para 5,
    #: mas como parte do pacote do Reanalyse — trocar só isto não é seguir o paper.
    n_step: int = 10
    #: Passos do desenrolar no treino. É o que obriga o modelo a ser útil por mais de um
    #: passo à frente — com K=1 ele vira um crítico caro.
    unroll: int = 5

    lr: float = 3e-4
    #: Decaimento linear do `lr` até o fim do orçamento, como no PPO e no ACKTR. `0`
    #: mantém constante.
    lr_final: float = 5e-5
    max_grad_norm: float = 5.0
    batch_size: int = 256
    memory_size: int = 50_000
    #: Com 1, os 5 M passos compravam ~4.900 atualizações contra as ~38.300 do PPO. O
    #: passo de gradiente aqui é caro (o desenrolar de `unroll` passos), então 8 sai ~30%
    #: mais lento por iteração — bem mais que os ~5% do AlphaZero. Ver §2.1.
    #:
    #: **O número que isto produz merece ser dito.** `8 × batch_size 256 = 2048` amostras
    #: de gradiente por iteração contra `num_envs 64 × rollout 16 = 1024` passos novos:
    #: **2,0 amostras por estado**. O paper usa 0,1 no MuZero puro e sobe justamente para
    #: **2,0** no MuZero Reanalyse (Apêndice H) — e o Reanalyse existe porque reúso alto
    #: precisa de alvo fresco: ele **refaz a busca** com a rede atual em 80% das
    #: atualizações e usa rede alvo para o bootstrap de valor. Aqui não há nem um nem
    #: outro. Estamos no regime de reúso do Reanalyse **sem** o Reanalyse, e é a hipótese
    #: mais forte para a oscilação depois da do §2.31. Ver `docs/REVISAO_ALGORITMOS.md`.
    epochs_por_iter: int = 8

    temp_inicio: float = 1.0
    temp_fim: float = 0.25
    temp_frac: float = 0.5
    #: `"lance"` usa `temp_passos` (o esquema de jogo de tabuleiro, o que está aqui hoje).
    #: `"treino"` é o de Atari: amostra durante o episódio inteiro, com τ em degraus por
    #: fração do orçamento. Ver §2.34.
    temp_esquema: str = "lance"

    # ------------------------------------------------------------------------------
    # Reanalyse (Apêndice H). Ver §2.32.
    # ------------------------------------------------------------------------------

    #: Expoente `α` do replay priorizado do Apêndice G — `P(i) ∝ p_i^α`, com
    #: `p_i = |ν_i − z_i|`: a distância entre o valor que a **busca** encontrou na raiz e
    #: o retorno de n passos que o jogo de fato entregou. `0` sorteia uniforme, que é o
    #: que este repositório sempre fez (e é o que o paper faz nos jogos de tabuleiro; em
    #: Atari ele prioriza, com `α = β = 1`).
    #:
    #: Repare que as duas quantidades são fixas no instante da coleta, então a prioridade
    #: **não é atualizada** depois — ao contrário da do DQN, que segue o erro TD atual.
    #: Isso torna a implementação bem mais simples e é o que o paper especifica.
    per: float = 0.0
    #: Expoente `β` da correção de viés de amostragem. `w_i = (1/N · 1/P(i))^β`, e o paper
    #: usa `β = 1` — correção total, sem o *annealing* que o PER do DQN faz.
    per_beta: float = 1.0

    #: Fração de cada minilote cujo alvo de política do **passo 0** é refeito com a rede
    #: atual, antes do passo de gradiente. `0,8` é o número do paper; `0` desliga.
    #:
    #: Por que isto existe: este repositório faz `epochs_por_iter × batch_size` amostras
    #: de gradiente contra `num_envs × rollout` passos novos — **2,0 amostras por
    #: estado**, que é exatamente o número do Reanalyse (o MuZero puro usa 0,1). E o
    #: Reanalyse não é só um número de reúso: ele existe porque reúso alto precisa de
    #: alvo fresco. Sem ele, o alvo de visitas de uma amostra veio de uma rede `g` de
    #: dezenas de iterações atrás e é treinado contra um modelo que já se moveu.
    #:
    #: O alvo refeito é **escrito de volta no buffer**, então o trabalho não se perde: uma
    #: linha refrescada continua fresca nos sorteios seguintes.
    #:
    #: **Escopo, dito com todas as letras.** Só o passo 0 é refeito, porque só a
    #: observação do passo 0 é guardada — os passos `1..K` do desenrolar precisariam das
    #: observações seguintes. Isso cobre exatamente o termo que a métrica oficial mede
    #: (§2.31) e deixa de fora os imaginados. O alvo de **valor** também não é refeito:
    #: `z` é um retorno de n passos com bootstrap, e refazê-lo exigiria a rede alvo do
    #: Apêndice H mais o estado em `t+n`, que o buffer não guarda. Isto é, portanto, o
    #: Reanalyse **da política**, e não o Apêndice H inteiro.
    reanalise: float = 0.0
    #: Orçamento de busca do Reanalyse. `0` usa `num_simulations`, que é o que o paper
    #: faz. Baixar é o botão de custo — e é um desvio, porque produz um alvo de qualidade
    #: menor que o da coleta.
    reanalise_sims: int = 0

    #: **A cabeça de continuação — e ela NÃO é do paper.** O MuZero não prevê terminação:
    #: o modelo aprende que morrer rende a recompensa terminal e segue rolando. Em Atari
    #: isso basta. Aqui não, e o número está medido em `runs/muzero/unroll5_apendice_h`:
    #:
    #: ===========================  =======  ========  ========
    #:                               letal    segura    margem
    #: ===========================  =======  ========  ========
    #: Q **real**                    −1,00    13,38     **14,38**
    #: Q que o modelo **imagina**    13,13    13,24     **0,11**
    #: ===========================  =======  ========  ========
    #:
    #: **13,38 dos 14,38 vêm de o episódio acabar**, não da recompensa de −1. Mesmo com a
    #: recompensa perfeita, um modelo sem terminação enxergaria margem 1,0 — 14× menos que
    #: a real. É por isso que a busca troca a ação do prior em 0,73% dos lances e que
    #: `c_puct` é inerte de 1,5 a 12: não há sinal para o PUCT amplificar.
    #:
    #: O `MCTS` **já sabe** usar isto, sem uma linha de mudança: ele lê `done` da dinâmica,
    #: para a descida num nó terminal, não o expande, e zera o valor dele no backup. O que
    #: faltava era alguém dizer `done` — a `DinamicaAprendida` devolvia zeros por não ter
    #: quem previsse.
    #:
    #: Ganha a marca `+cont` na variante **sempre**, porque é desvio declarado: uma
    #: execução com esta cabeça não é o MuZero do paper e não pode dividir a identidade
    #: `(algo, variant, seed)` com uma que é. Ver `docs/BUSCA_DEGENERADA.md`.
    cabeca_cont: bool = False
    #: Peso da entropia cruzada binária da continuação. `1,0` a põe no mesmo patamar da
    #: recompensa, que é onde ela pertence: as duas são a âncora do modelo no mundo.
    coef_cont: float = 1.0
    #: **A cabeça sozinha não conserta nada, e é por isto.** A coleta amostra da política
    #: de visitas **já mascarada** — `VecSnake.action_mask()` barra a ação que mata no
    #: passo seguinte, e isso é contrato de ambiente, vale para todos os agentes. Então a
    #: fita que treina `g` tem **0,063%** de transições letais, e todas elas são beco sem
    #: saída (o caso em que as três matam e a máscara libera as três). Fora do beco, a
    #: cobertura é **zero**. Enquanto isso a árvore, que não tem máscara abaixo da raiz,
    #: consulta `g` sobre um espaço em que **11,57%** dos pares `(estado, ação)` são
    #: letais. A entropia cruzada binária sobre 0,063% de positivos colapsa em "sempre
    #: continua", que é exatamente onde estamos.
    #:
    #: A supervisão que falta já existe e é de graça: **a própria máscara**. Em cada
    #: estado visitado o ambiente já disse quais das três ações matam — o agente recebe
    #: esse vetor a cada passo e ele já está no buffer (`_buf_mask`). Treinar a cabeça
    #: contra ele, para as três ações a partir do estado da raiz, leva a cobertura de
    #: 0,063% para os mesmos 11,57% que a árvore pergunta. Não é simulação contrafactual
    #: nem espiada no futuro: é ensinar ao modelo o que o agente já sabe.
    #:
    #: Custa três aplicações de `g` por amostra, contra as `unroll` que o desenrolar já
    #: faz — ~60% mais chamadas de dinâmica por passo de gradiente com `unroll = 5`.
    #:
    #: Fica em campo próprio, e não junto de `cabeca_cont`, porque o par
    #: `+cont` contra `+cont` com máscara **é a medição**: se a cabeça sozinha for inerte e
    #: a com máscara funcionar, o que faltava era cobertura, não capacidade.
    #:
    #: Um ruído de rótulo conhecido: no beco sem saída a máscara libera as três ações, e
    #: aí ela ensina "continua" onde o certo é "acabou". São 0,06% dos estados, e a
    #: supervisão de `done` de verdade cobre justamente esses.
    cont_da_mascara: bool = True

    #: Onde a probabilidade de fim vira decisão binária na árvore. `0,5` é o natural; o
    #: campo existe porque errar para o lado de **achar que morreu** é barato (a busca
    #: descarta um ramo) e errar para o outro é o que se está consertando.
    limiar_cont: float = 0.5

    #: **A peça que faltava do Apêndice H.** Período, em iterações, da cópia `θ → θ⁻`.
    #: `0` desliga e mantém o comportamento histórico: o bootstrap do alvo de valor é o
    #: `ν` da **busca**, gravado no instante da coleta.
    #:
    #: O paper é literal sobre o que entra no lugar dele: *"a target network `v⁻ = f_θ⁻(s⁰)`,
    #: based on recent parameters `θ⁻`, is used to provide a fresher, stable n-step
    #: bootstrapped target for the value function"*, com
    #: `z_t = u_{t+1} + γu_{t+2} + … + γⁿ⁻¹u_{t+n} + γⁿ v⁻_{t+n}`.
    #:
    #: As duas palavras do paper — *fresher* e *stable* — dizem por que isto não é um
    #: detalhe aqui. O `ν` da busca envelhece **duas** vezes: ele foi produzido por uma
    #: rede de até `memory_size / (num_envs · rollout)` iterações atrás (49, no padrão) e
    #: por uma busca que percorreu uma `g` daquela época. Com 2,0 amostras de gradiente por
    #: estado — o reúso do Apêndice H, que este repositório já pratica —, cada amostra é
    #: treinada vinte vezes contra esse alvo velho. O `θ⁻` corta a primeira metade do
    #: envelhecimento sem custar busca: são `T` passagens de `h`+`f` por iteração, contra
    #: as `num_simulations · T` que o Reanalyse do alvo de política custa.
    #:
    #: **O que ele não faz.** Não é rede alvo do estilo DQN sobre o próprio alvo de
    #: treino: aqui ela entra só no **bootstrap** do retorno de n passos, exatamente onde
    #: o paper a põe. E ela usa a observação real, então só `h` e `f` têm cópia — `g` não
    #: participa do bootstrap.
    #:
    #: Ao retomar de um checkpoint a cópia é refeita a partir dos pesos atuais, e não
    #: restaurada: `θ⁻` é por definição "parâmetros recentes", e ressincronizar uma vez
    #: numa retomada é uma perturbação limitada — guardar mais um par de redes no `.npz`
    #: para evitá-la não se paga.
    rede_alvo: int = 0

    # ------------------------------------------------------------------------------
    # Apêndice F — a cabeça categórica e a transformação de escala. Ver §2.33.
    # ------------------------------------------------------------------------------

    #: Átomos do suporte discreto do valor e da recompensa. `0` mantém a cabeça escalar
    #: com erro quadrático, que é o que este repositório sempre teve.
    #:
    #: O paper não faz regressão escalar: ele projeta o alvo num **suporte discreto** com
    #: two-hot (um alvo de 3,7 vira peso 0,3 no átomo 3 e 0,7 no átomo 4) e treina a
    #: cabeça com **entropia cruzada**, lendo o número de volta pela esperança da softmax.
    #: São 601 átomos para uma faixa de `[-300, 300]` em Atari; aqui a faixa é a do
    #: `symlog`, `[-LIMITE, +LIMITE]`, então 121 átomos dão o mesmo espaçamento relativo.
    #:
    #: Por que isto pode importar aqui: com a cabeça escalar, `perda_v` é um MSE cuja
    #: escala depende do alvo e cujo gradiente cresce com o erro — e §2.31 mediu o valor
    #: em `[6,7; 17,5]` de banda na escala real, que é o número que a árvore soma no
    #: backup. Entropia cruzada sobre um suporte fixo tem gradiente limitado e calibra
    #: uma distribuição em vez de um ponto.
    n_suporte: int = 0
    #: Teto do suporte, **na escala real**. O paper usa 601 átomos em `[-300, 300]`
    #: porque um retorno de Atari é grande; copiar esses números aqui daria resolução de
    #: ~3 pontos perto de zero, num jogo cujo valor medido vive entre 0 e ~11. Dimensionar
    #: pelo domínio é o que preserva o espírito: com 60 e 121 átomos, a resolução perto de
    #: zero fica em ~0,07 e perto de 10 em ~0,75, para as duas transformações.
    teto_suporte: float = 60.0
    #: `"symlog"` é o que está aqui desde §2.28 (DreamerV3). `"h"` é a do paper —
    #: `h(x) = sign(x)(√(|x|+1) − 1 + εx)`, do R2D2, com `ε = 0,001`. As duas comprimem;
    #: a `h` cresce como √x e a `symlog` como log x, então a `h` preserva mais resolução
    #: longe de zero, que é onde o valor deste jogo vive quando o agente é bom.
    transformacao: str = "symlog"

    #: **0,25 é o valor do paper**, não um chute: o Apêndice H baixa o alvo de valor para
    #: 0,25 contra 1,0 de política e recompensa, e diz por quê — "avoid overfitting of the
    #: value function". Subir isto é ir contra o paper, não em direção a ele.
    coef_valor: float = 0.25
    coef_recompensa: float = 1.0

    sims_avaliacao: int = 24


class MuZero(AgentBase):
    algo = "muzero"

    def __init__(self, cfg: MuZeroConfig = None, variant=None):
        cfg = cfg or MuZeroConfig()
        # `+cont` é desvio do paper e aparece no nome. Ver `MuZeroConfig.cabeca_cont`.
        padrao = f"unroll{cfg.unroll}" + ("+cont" if cfg.cabeca_cont else "")
        super().__init__(cfg, variant=variant or padrao)
        keras.utils.set_random_seed(cfg.seed)

        self.h = build_representacao(cfg.board_size, cfg.net)
        self.g = build_dinamica(cfg.board_size, cfg.net, n_suporte=cfg.n_suporte,
                                cabeca_cont=cfg.cabeca_cont)
        self.f = build_predicao(cfg.board_size, cfg.net, n_suporte=cfg.n_suporte)
        # os átomos vivem na escala **transformada**, e são constantes do grafo
        if cfg.n_suporte > 0:
            teto = float(self._comprime(tf.constant(cfg.teto_suporte)).numpy())
            self.atomos = tf.constant(
                np.linspace(-teto, teto, cfg.n_suporte, dtype=np.float32))
            self.passo_suporte = float(2 * teto / (cfg.n_suporte - 1))
        else:
            self.atomos, self.passo_suporte = None, 0.0
        self.largura = PRESETS[cfg.net][0]

        self.optimizer = keras.optimizers.Adam(cfg.lr, clipnorm=cfg.max_grad_norm)
        self.optimizer.build(self._variaveis())

        #: `θ⁻` do Apêndice H: só `h` e `f`, porque o bootstrap lê a observação real.
        self.h_alvo = self.f_alvo = None
        if cfg.rede_alvo > 0:
            self.h_alvo = build_representacao(cfg.board_size, cfg.net)
            self.f_alvo = build_predicao(cfg.board_size, cfg.net,
                                         n_suporte=cfg.n_suporte)
            self._sincroniza_alvo()

        self.env = VecSnake(cfg.num_envs, cfg.board_size,
                            rng=np.random.default_rng(cfg.seed))
        self.obs, self.mask = self.env.reset()
        self.rng = np.random.default_rng(cfg.seed + 1)

        self.mcts = MCTS(self._avaliar_oculto, board_size=cfg.board_size,
                         gamma=cfg.gamma, num_simulations=cfg.num_simulations,
                         c_puct=cfg.c_puct, dirichlet_alpha=cfg.dirichlet_alpha,
                         dirichlet_frac=cfg.dirichlet_frac,
                         fpu=cfg.fpu, q_normalizado=cfg.q_normalizado,
                         desempate=cfg.desempate,
                         dinamica=DinamicaAprendida(self._passo_dinamica),
                         rng=np.random.default_rng(cfg.seed + 2))

        forma = (cfg.board_size, cfg.board_size, N_CHANNELS)
        M, K = cfg.memory_size, cfg.unroll
        self._buf_obs = np.zeros((M, *forma), dtype=np.float32)
        self._buf_mask = np.ones((M, N_ACTIONS), dtype=bool)
        self._buf_act = np.zeros((M, K), dtype=np.int32)
        self._buf_pi = np.zeros((M, K + 1, N_ACTIONS), dtype=np.float32)
        self._buf_z = np.zeros((M, K + 1), dtype=np.float32)
        self._buf_r = np.zeros((M, K), dtype=np.float32)
        #: 1 = o episódio continua depois desta transição. Alvo da cabeça `cont`.
        self._buf_cont = np.ones((M, K), dtype=np.float32)
        #: Quais passos do desenrolar são reais. Ver a nota em `collect`.
        self._buf_vivo = np.zeros((M, K + 1), dtype=np.float32)
        #: `|ν − z|` do Apêndice G, gravado na coleta e nunca mais tocado.
        self._buf_prio = np.zeros(M, dtype=np.float32)
        self._pos, self._cheio = 0, 0

    def _variaveis(self):
        return (self.h.trainable_variables + self.g.trainable_variables
                + self.f.trainable_variables)

    def on_model_reloaded(self):
        self.optimizer = keras.optimizers.Adam(self.cfg.lr,
                                               clipnorm=self.cfg.max_grad_norm)
        self.optimizer.build(self._variaveis())
        # `θ⁻` não viaja no checkpoint — é reconstruído dos pesos atuais. Ver `rede_alvo`.
        self._sincroniza_alvo()

    # -------------------------------------------------------- modelo -> busca
    @property
    def model(self):
        """O `AgentBase` salva `self.model`; para o MuZero o que interessa é `h`+`f`."""
        return self._modelo_politica()

    @model.setter
    def model(self, _):
        pass          # o estado real vive em h, g, f

    def _modelo_politica(self):
        """Modelo `observação → [logits, valor]`, para a política pura e o checkpoint."""
        if getattr(self, "_mp", None) is None and hasattr(self, "h"):
            inp = keras.Input(shape=(self.cfg.board_size, self.cfg.board_size,
                                     N_CHANNELS))
            logits, valor = self.f(self.h(inp))
            self._mp = keras.Model(inp, [logits, valor], name="muzero_politica")
        return getattr(self, "_mp", None)

    #: Teto do valor antes do `symexp`, igual ao do AlphaZero: uma cabeça que divergiu
    #: vira número grande e finito em vez de envenenar a árvore inteira.
    LIMITE_SYMLOG = 6.0

    @staticmethod
    def _symlog(x):
        return tf.sign(x) * tf.math.log1p(tf.abs(x))

    @staticmethod
    def _symexp(x):
        x = tf.clip_by_value(x, -MuZero.LIMITE_SYMLOG, MuZero.LIMITE_SYMLOG)
        return tf.sign(x) * tf.math.expm1(tf.abs(x))

    #: `ε` da transformação do paper. Existe para `h` ser invertível e ter derivada
    #: limitada longe de zero; sem ele a inversa explode.
    EPS_H = 1e-3
    #: O teto do `symexp` vale ~402 na escala real (`e⁶ − 1`). `h` cresce como √x, então
    #: o **mesmo** teto real pede um limite diferente: `h(402) ≈ 19,5`. Reusar o 6,0 aqui
    #: cortaria o valor em 47 — um teto que este jogo pode encostar, e um corte que não
    #: levanta exceção nenhuma: só devolve um valor sistematicamente baixo para a árvore.
    LIMITE_H = 19.5

    @staticmethod
    def _h(x):
        """`sign(x)(√(|x|+1) − 1 + εx)` — R2D2, e o que o Apêndice F do MuZero usa."""
        return tf.sign(x) * (tf.sqrt(tf.abs(x) + 1.0) - 1.0) + MuZero.EPS_H * x

    @staticmethod
    def _h_inv(x):
        """A inversa fechada de `_h`. Vale a pena escrever a conta porque errá-la não
        levanta exceção nenhuma — só devolve um valor sistematicamente torto para a
        árvore somar no backup."""
        x = tf.clip_by_value(x, -MuZero.LIMITE_H, MuZero.LIMITE_H)
        e = MuZero.EPS_H
        a = tf.abs(x)
        raiz = tf.sqrt(1.0 + 4.0 * e * (a + 1.0 + e))
        return tf.sign(x) * (tf.square((raiz - 1.0) / (2.0 * e)) - 1.0)

    def _comprime(self, x):
        return self._h(x) if self.cfg.transformacao == "h" else self._symlog(x)

    def _descomprime(self, x):
        return self._h_inv(x) if self.cfg.transformacao == "h" else self._symexp(x)

    def _do_suporte(self, saida):
        """Saída da cabeça → escalar **na escala transformada**.

        É a única costura entre a cabeça escalar e a categórica: com `n_suporte = 0` ela
        só tira a dimensão sobrando; com suporte, é a esperança da softmax sobre os
        átomos. Todo o resto do agente continua vendo um escalar.
        """
        if self.cfg.n_suporte <= 0:
            return tf.squeeze(saida, -1)
        return tf.reduce_sum(tf.nn.softmax(saida) * self.atomos, -1)

    def _dois_quentes(self, x):
        """Escalar na escala transformada → alvo two-hot `(..., n_suporte)`.

        Um alvo de 3,7 num suporte de passo 1 vira 0,3 no átomo 3 e 0,7 no átomo 4 — a
        projeção que faz a esperança da distribuição reproduzir o número exato.
        """
        n = self.cfg.n_suporte
        x = tf.clip_by_value(x, self.atomos[0], self.atomos[-1])
        pos = (x - self.atomos[0]) / self.passo_suporte
        baixo = tf.floor(pos)
        peso = pos - baixo
        i = tf.cast(baixo, tf.int32)
        return (tf.one_hot(i, n) * (1.0 - peso)[..., None]
                + tf.one_hot(tf.minimum(i + 1, n - 1), n) * peso[..., None])

    def _perda_escalar(self, saida, alvo):
        """Entropia cruzada com suporte; erro quadrático sem. Mesma assinatura, para o
        laço do desenrolar não precisar saber qual dos dois está ligado."""
        if self.cfg.n_suporte <= 0:
            return tf.square(tf.squeeze(saida, -1) - alvo)
        return -tf.reduce_sum(self._dois_quentes(alvo) * tf.nn.log_softmax(saida), -1)

    def _recompensa_real(self, r):
        """A recompensa que o backup soma. Espelha `alvo_r` em `_passo`: comprimida só
        quando há suporte."""
        return self._descomprime(r) if self.cfg.n_suporte > 0 else r

    def _valor_real(self, valor):
        """A escala que o MCTS precisa: ele soma `recompensa + γ·valor`, e a recompensa
        é a que a rede `g` prevê, na escala do mundo."""
        return self._descomprime(valor) if self.cfg.valor_symlog else valor

    @tf.function(reduce_retracing=True)
    def _repr_predicao(self, obs, mask):
        s = self.h(obs, training=False)
        logits, valor = self.f(s, training=False)
        logits = tf.where(mask, logits, tf.fill(tf.shape(logits), MASK_NEG))
        return s, tf.nn.softmax(logits), self._valor_real(self._do_suporte(valor))

    @tf.function(reduce_retracing=True)
    def _predicao(self, s):
        logits, valor = self.f(s, training=False)
        return tf.nn.softmax(logits), self._valor_real(self._do_suporte(valor))

    @tf.function(reduce_retracing=True)
    def _dinamica_tf(self, s, planos):
        saida = self.g([s, planos], training=False)
        novo, r = saida[0], saida[1]
        # `cont` é probabilidade de **continuar**; a árvore quer `done`. Sem a cabeça,
        # zeros — que é o MuZero do paper: episódio nenhum termina dentro da árvore.
        if self.cfg.cabeca_cont:
            fim = 1.0 - tf.sigmoid(tf.reshape(saida[2], [-1]))
        else:
            fim = tf.zeros(tf.shape(novo)[0], dtype=tf.float32)
        return novo, self._recompensa_real(self._do_suporte(r)), fim

    def _planos_de_acao(self, acoes, n):
        b = self.cfg.board_size
        planos = np.zeros((n, b, b, N_ACTIONS), dtype=np.float32)
        planos[np.arange(n), :, :, acoes] = 1.0
        return planos

    def _passo_dinamica(self, estados, acoes):
        """A interface que `DinamicaAprendida` consome: `(estado', recompensa, terminal)`.

        `terminal` é booleano e não probabilidade porque é assim que o `MCTS` o usa — ele
        para a descida e zera o backup, decisões binárias. `limiar_cont` é onde a
        probabilidade vira decisão; sem a cabeça, é sempre `False`.
        """
        planos = self._planos_de_acao(acoes, len(acoes))
        novo, r, fim = self._dinamica_tf(tf.convert_to_tensor(estados),
                                         tf.convert_to_tensor(planos))
        terminal = (fim.numpy() > self.cfg.limiar_cont) if self.cfg.cabeca_cont \
            else np.zeros(len(acoes), dtype=bool)
        return novo.numpy(), r.numpy(), terminal

    def _avaliar_oculto(self, estados, mask):
        """Priors e valores a partir de estados ocultos — o que o MCTS chama."""
        p, v = self._predicao(tf.convert_to_tensor(np.asarray(estados,
                                                              dtype=np.float32)))
        p = p.numpy()
        m = np.asarray(mask)
        if m.shape == p.shape and not m.all():
            p = np.where(m, p, 0.0)
            p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
        return p, v.numpy()

    def _sincroniza_alvo(self):
        """`θ⁻ ← θ`. Chamado na construção, na retomada e a cada `rede_alvo` iterações."""
        if self.h_alvo is None:
            return
        self.h_alvo.set_weights(self.h.get_weights())
        self.f_alvo.set_weights(self.f.get_weights())

    @tf.function(reduce_retracing=True)
    def _valor_do_alvo(self, obs):
        """`v⁻ = f_θ⁻(h_θ⁻(o))`, na escala real — a que o retorno de n passos soma."""
        _logits, valor = self.f_alvo(self.h_alvo(obs, training=False), training=False)
        return self._valor_real(self._do_suporte(valor))

    def politica(self):
        """Política pura de `h`+`f`, sem busca — a curva oficial do contrato."""
        modelo = self._modelo_politica()

        def fn(obs, mask):
            logits, _ = modelo(obs, training=False)
            return np.where(mask, np.asarray(logits), MASK_NEG).astype(np.float32)
        return fn

    @tf.function(reduce_retracing=True)
    def _representacao(self, obs):
        return self.h(obs, training=False)

    def _busca(self, obs, mask, ruido=False, busca=None):
        """Roda o MCTS a partir da observação: `h` uma vez, depois só a dinâmica.

        Usa `_representacao` e **não** `_repr_predicao`: o `MCTS.run` avalia a raiz por
        conta própria, então pedir priors e valor aqui seria uma segunda passagem da cabeça
        de predição por jogada, jogada fora. Custo, não correção — mas custo justamente no
        lugar onde ele é o argumento da coluna separada.
        """
        s = self._representacao(tf.convert_to_tensor(obs)).numpy()
        arvore = busca if busca is not None else self.mcts
        return arvore.run(s, mask, s, adicionar_ruido=ruido)

    def avaliar_com_busca(self, episodes=1000, num_simulations=None, seed=123,
                          num_envs=None, max_segundos=None, verbose=False):
        """O protocolo oficial, mas escolhendo com MCTS — a **coluna separada** da tabela.

        Mesmo desenho do `AlphaZero.avaliar_com_busca`, com a diferença que é justamente o
        ponto do MuZero: a árvore percorre `g`, não o `VecSnake`. O ambiente aqui só avança
        o jogo de verdade entre as jogadas — a busca nunca o consulta.

        A contabilidade é a de `AgentBase.rodar_protocolo`, compartilhada com o AlphaZero
        para que as duas colunas não possam divergir.
        """
        cfg = self.cfg
        busca = MCTS(self._avaliar_oculto, board_size=cfg.board_size, gamma=cfg.gamma,
                     num_simulations=num_simulations or cfg.sims_avaliacao,
                     c_puct=cfg.c_puct, fpu=cfg.fpu, q_normalizado=cfg.q_normalizado,
                     desempate=cfg.desempate,
                     dinamica=DinamicaAprendida(self._passo_dinamica),
                     rng=np.random.default_rng(seed))

        def escolher(env, obs, mask):
            visitas, _ = self._busca(obs, mask, busca=busca)
            return visitas.argmax(1).astype(np.int32)

        st = self.rodar_protocolo(escolher, episodes=episodes, seed=seed,
                                  num_envs=num_envs, max_segundos=max_segundos,
                                  verbose=verbose)
        st["num_simulations"] = busca.num_simulations
        return st

    # -------------------------------------------------------------------- coleta
    def temperatura(self):
        """Escalar (fração do treino) ou `(N,)` (por lance do episódio, o do paper).

        Ver a nota homônima em `alphazero.py`: com o agendamento por fração do treino,
        metade do orçamento inteiro é jogada com τ = 1, inclusive nas posições apertadas.
        """
        cfg = self.cfg
        if cfg.temp_esquema == "treino":
            # Apêndice D, Atari: os degraus são por passo de TREINO e valem para o
            # episódio inteiro. Um escalar, e de propósito — o lance não entra na conta.
            f = self.frac()
            return 1.0 if f < 0.5 else (0.5 if f < 0.75 else 0.25)
        if cfg.temp_passos > 0:
            return np.where(self.env.steps < cfg.temp_passos,
                            cfg.temp_inicio, cfg.temp_fim).astype(np.float64)
        f = min(1.0, self.frac() / max(cfg.temp_frac, 1e-9))
        return cfg.temp_inicio + f * (cfg.temp_fim - cfg.temp_inicio)

    def collect(self):
        cfg = self.cfg
        T, N, K = cfg.rollout, cfg.num_envs, cfg.unroll

        obs_b = np.empty((T, N, cfg.board_size, cfg.board_size, N_CHANNELS), np.float32)
        mask_b = np.empty((T, N, N_ACTIONS), bool)
        pi_b = np.empty((T, N, N_ACTIONS), np.float32)
        v_b = np.empty((T, N), np.float32)
        act_b = np.empty((T, N), np.int32)
        rew_b = np.empty((T, N), np.float32)
        done_b = np.empty((T, N), np.float32)

        scores, vitorias, temps = [], 0, []
        for t in range(T):
            obs_b[t], mask_b[t] = self.obs, self.mask
            # com `temp_passos` a temperatura depende do lance de cada ambiente, e os N
            # ambientes estão em lances diferentes: tem que ser lida a cada passo
            temp = self.temperatura()
            temps.append(float(np.mean(temp)))
            visitas, valores = self._busca(self.obs, self.mask, ruido=True)
            pi = MCTS.politica_das_visitas(visitas, temp)
            # o alvo de treino não precisa ser a distribuição que escolheu a ação: no
            # AlphaZero/MuZero ele é a contagem de visitas crua
            pi_b[t] = (pi if cfg.temp_alvo <= 0
                       else MCTS.politica_das_visitas(visitas, cfg.temp_alvo))
            v_b[t] = valores
            a = (pi.cumsum(1) > self.rng.random((N, 1))).argmax(1).astype(np.int32)
            act_b[t] = a
            self.obs, self.mask, r, d, info = self.env.step(a)
            self.registra_fim(info)
            if info["trunc_idx"].size:       # fome é truncamento, não terminação
                _, _, v_f = self._repr_predicao(
                    tf.convert_to_tensor(info["final_obs"]),
                    tf.convert_to_tensor(info["final_mask"]))
                r = self.bootstrap_truncados(info, r, v_f.numpy(), cfg.gamma)
            rew_b[t], done_b[t] = r, d.astype(np.float32)
            scores.extend(info["scores"].tolist())
            vitorias += info["wins"]

        # alvo de valor por passo: n passos + bootstrap no valor da busca
        # O `n` encolhe no fim da janela. Com `rollout=16` e `n_step=10`, o estado
        # `t + n_step` está fora do buffer para todo `t >= 6` — e a versão anterior
        # simplesmente **não fazia bootstrap** nesses casos: dez dos dezesseis passos
        # tratavam o fim da coleta como fim de episódio, e num jogo de recompensa esparsa
        # isso é um alvo quase sempre igual a zero, que ainda por cima realimenta a busca.
        # Encurtar o horizonte e fazer bootstrap no último estado disponível troca um
        # pouco de viés de horizonte por um alvo que não é puxado para zero.
        # Ver `docs/REVISAO_ALGORITMOS.md` §2.5.
        # `bootstrap_fim_janela` acrescenta uma linha `T`: o valor da REDE no estado em que
        # a coleta parou. Menos preciso que o resto do vetor, que é valor de busca — e
        # ainda assim melhor que tratar o fim da janela como fim de episódio.
        # `rede_alvo` troca a **fonte** desse bootstrap, e é o Apêndice H: em vez do `ν`
        # que a busca achou na raiz no instante da coleta, o valor que `θ⁻` dá para a
        # mesma observação. Ver `MuZeroConfig.rede_alvo`. O resto da conta — quantos
        # passos, onde ela para, o desconto — não muda.
        v_fonte = v_b
        if self.h_alvo is not None:
            v_fonte = np.stack(
                [self._valor_do_alvo(tf.convert_to_tensor(obs_b[t])).numpy()
                 for t in range(T)]).astype(np.float32)

        if cfg.bootstrap_fim_janela:
            if self.h_alvo is not None:
                v_fim = self._valor_do_alvo(tf.convert_to_tensor(self.obs))
            else:
                _, _, v_fim = self._repr_predicao(tf.convert_to_tensor(self.obs),
                                                  tf.convert_to_tensor(self.mask))
            v_boot = np.concatenate([v_fonte, v_fim.numpy().astype(np.float32)[None]],
                                    axis=0)
            limite = T                  # o passo T-1 passa a ter para onde olhar
        else:
            v_boot = v_fonte
            limite = T - 1              # o padrão do §2.5: um passo sem bootstrap, e só ele

        z = np.zeros((T, N), np.float32)
        for t in range(T):
            g = np.zeros(N, np.float32)
            desc = np.ones(N, np.float32)
            vivo = np.ones(N, bool)
            n = min(cfg.n_step, limite - t)     # 0 só no último passo, e só sem bootstrap
            for k in range(n):
                g += desc * rew_b[t + k] * vivo
                vivo &= done_b[t + k] < 0.5
                desc *= cfg.gamma
            if n > 0:
                g += desc * v_boot[t + n] * vivo
            else:                               # t = T-1: não há estado seguinte aqui
                g += rew_b[t]
            z[t] = g

        # Cada amostra guarda o desenrolar de K passos que vem depois dela — e **nem todo
        # passo é real**. O `VecSnake` reseta sozinho ao terminar, então uma janela que
        # atravessa a morte da cobra continua em índices que pertencem a uma partida NOVA,
        # sorteada, com a cobra em outro lugar. Sem máscara, `g` é treinada a prever a
        # recompensa desse outro jogo — e a perda de recompensa é, segundo o docstring
        # deste módulo, "a única âncora que liga o estado oculto ao mundo". Medido no
        # cenário do contrato (`T=16`, `K=5`), **25% das amostras atravessam pelo menos uma
        # morte**.
        #
        # A mesma máscara resolve o outro buraco: antes, as `K` últimas linhas da janela
        # eram simplesmente descartadas (`validos = T - K`), o que jogava fora **31% dos
        # passos coletados** — que continuavam contados no orçamento de 5 M. Agora os
        # passos que cairiam fora da janela são mascarados em vez de a linha inteira ser
        # jogada fora, e as `T` linhas viram amostra.
        vivo_k = np.ones((T, N, K + 1), np.float32)
        for t in range(T):
            for j in range(1, K + 1):
                dentro = 1.0 if t + j <= T - 1 else 0.0
                anterior = min(t + j - 1, T - 1)
                vivo_k[t, :, j] = (vivo_k[t, :, j - 1]
                                   * (done_b[anterior] < 0.5).astype(np.float32)
                                   * dentro)

        idx = np.arange(T)
        # o índice é grampeado para a leitura não estourar; o que ele lê a mais está
        # zerado pela máscara
        def _janela(fonte, k):
            return fonte[np.minimum(idx + k, T - 1)]

        self._guardar(
            obs_b[idx].reshape(-1, *obs_b.shape[2:]),
            mask_b[idx].reshape(-1, N_ACTIONS),
            np.stack([_janela(act_b, k) for k in range(K)], axis=-1).reshape(-1, K),
            np.stack([_janela(pi_b, k) for k in range(K + 1)], axis=1)
              .transpose(0, 2, 1, 3).reshape(-1, K + 1, N_ACTIONS),
            np.stack([_janela(z, k) for k in range(K + 1)], axis=-1).reshape(-1, K + 1),
            np.stack([_janela(rew_b, k) for k in range(K)], axis=-1).reshape(-1, K),
            vivo_k.reshape(-1, K + 1),
            # continuação: 1 quando a transição `t+k` **não** encerrou o episódio. Mesma
            # janela e mesma máscara da recompensa — o passo em que a cobra morre é real
            # (ela estava viva entrando nele) e é justamente o que a cabeça precisa ver.
            np.stack([1.0 - _janela(done_b, k) for k in range(K)], axis=-1).reshape(-1, K),
            # `|ν − z|`: o quanto a busca e o jogo discordaram naquele estado. Não é o
            # erro da rede — é o erro do alvo, e por isso não muda depois.
            prio=np.abs(v_b - z).reshape(-1),
        )

        self.global_step += T * N
        self.episodes += len(scores)
        return {
            "train_score_mean": float(np.mean(scores)) if scores else None,
            "n_episodes": len(scores),
            "wins": vitorias,
            "temperatura": float(np.mean(temps)),
            "valor_busca": float(v_b.mean()),
            "memoria": self._cheio,
        }

    def _guardar(self, obs, mask, act, pi, z, r, vivo, cont=None, prio=None):
        k = len(obs)
        idx = (self._pos + np.arange(k)) % self.cfg.memory_size
        self._buf_obs[idx] = obs
        self._buf_mask[idx] = mask
        self._buf_act[idx] = act
        self._buf_pi[idx] = pi
        self._buf_z[idx] = z
        self._buf_r[idx] = r
        self._buf_vivo[idx] = vivo
        self._buf_cont[idx] = 1.0 if cont is None else cont
        self._buf_prio[idx] = 0.0 if prio is None else prio
        self._pos = int((self._pos + k) % self.cfg.memory_size)
        self._cheio = min(self._cheio + k, self.cfg.memory_size)

    # -------------------------------------------------------------------- treino
    @staticmethod
    def _media_mascarada(x, m):
        """Média só sobre os passos reais. Denominador é a contagem, não o lote inteiro —
        senão a perda encolheria só porque a janela atravessou uma morte."""
        return tf.reduce_sum(x * m) / tf.maximum(tf.reduce_sum(m), 1.0)

    @tf.function(reduce_retracing=True)
    def _passo(self, obs, mask, act, pi_alvo, z, r_alvo, vivo, cont_alvo, w,
               coef_v, coef_r, coef_c):
        K = tf.shape(act)[1]
        with tf.GradientTape() as tape:
            s = self.h(obs, training=True)
            s_raiz = s
            logits, valor = self.f(s, training=True)
            logits = tf.where(mask, logits, tf.fill(tf.shape(logits), MASK_NEG))
            logp = tf.nn.log_softmax(logits)

            alvo_v = self._comprime(z) if self.cfg.valor_symlog else z
            # a recompensa só é comprimida quando há suporte: sem ele a cabeça é uma
            # regressão na escala do mundo, como sempre foi. Com suporte, alvo e átomos
            # têm de morar na mesma escala — senão a projeção two-hot satura no primeiro
            # átomo e a cabeça aprende a prever a borda.
            alvo_r = self._comprime(r_alvo) if self.cfg.n_suporte > 0 else r_alvo
            # o passo 0 fica separado: é o único que a métrica oficial mede, e sem
            # instrumentá-lo não dá para saber se a destilação falha nele ou nos passos
            # imaginados — a soma sozinha esconde os dois casos
            # `w` é o peso de importância do replay priorizado; sem PER ele é 1 em toda
            # linha e a média ponderada é a média. Ele entra como PESO DA MÁSCARA nos
            # passos do desenrolar, o que é exatamente a mesma conta e evita um segundo
            # caminho de redução para manter em pé.
            perda_pi_0 = -self._media_mascarada(
                tf.reduce_sum(pi_alvo[:, 0] * logp, -1), w)
            perda_v = self._media_mascarada(
                self._perda_escalar(valor, alvo_v[:, 0]), w)
            perda_pi_k = tf.constant(0.0)
            perda_r = tf.constant(0.0)
            perda_c = tf.constant(0.0)
            peso = (1.0 / self.cfg.unroll) if self.cfg.normaliza_unroll else 1.0

            for k in range(self.cfg.unroll):
                planos = tf.one_hot(act[:, k], N_ACTIONS)[:, None, None, :]
                planos = tf.tile(planos, [1, self.cfg.board_size,
                                          self.cfg.board_size, 1])
                saida_g = self.g([s, planos], training=True)
                s, rec = saida_g[0], saida_g[1]
                # escala de gradiente de 1/2: sem ela o gradiente que chega em `h` cresce
                # com o número de passos do desenrolar
                s = s * 0.5 + tf.stop_gradient(s) * 0.5

                logits_k, valor_k = self.f(s, training=True)
                logp_k = tf.nn.log_softmax(logits_k)
                # `vivo[:, j]` zera o que pertence a uma partida seguinte ou está fora
                # da janela. O passo `k` consome a ação e a recompensa do instante `t+k`
                # (precisa estar vivo lá, `vivo[:, k]`) e produz alvos do instante
                # `t+k+1` (`vivo[:, k + 1]`).
                perda_pi_k += peso * self._media_mascarada(
                    -tf.reduce_sum(pi_alvo[:, k + 1] * logp_k, -1), vivo[:, k + 1] * w)
                perda_v += peso * self._media_mascarada(
                    self._perda_escalar(valor_k, alvo_v[:, k + 1]), vivo[:, k + 1] * w)
                # a âncora do modelo no mundo real: sem ela a dinâmica pode inventar
                # qualquer física internamente consistente — e treiná-la contra a
                # recompensa de outra partida é pior que não treinar
                perda_r += peso * self._media_mascarada(
                    self._perda_escalar(rec, alvo_r[:, k]), vivo[:, k] * w)
                # a segunda âncora, quando ela existe: "este passo encerrou o episódio?".
                # Mesma máscara da recompensa — `vivo[:, k]` é estar vivo ENTRANDO no
                # passo, então a transição que mata entra na conta, que é o ponto.
                if self.cfg.cabeca_cont:
                    perda_c += peso * self._media_mascarada(
                        tf.nn.sigmoid_cross_entropy_with_logits(
                            labels=cont_alvo[:, k],
                            logits=tf.reshape(saida_g[2], [-1])),
                        vivo[:, k] * w)

            # a cobertura que a fita não tem: as três ações a partir da raiz, contra a
            # máscara que o ambiente já entregou. Ver `MuZeroConfig.cont_da_mascara`.
            if self.cfg.cabeca_cont and self.cfg.cont_da_mascara:
                alvo_m = tf.cast(mask, tf.float32)
                for a in range(N_ACTIONS):
                    planos_a = tf.one_hot(
                        tf.fill([tf.shape(obs)[0]], a), N_ACTIONS)[:, None, None, :]
                    planos_a = tf.tile(planos_a, [1, self.cfg.board_size,
                                                  self.cfg.board_size, 1])
                    saida_m = self.g([s_raiz, planos_a], training=True)
                    perda_c += self._media_mascarada(
                        tf.nn.sigmoid_cross_entropy_with_logits(
                            labels=alvo_m[:, a],
                            logits=tf.reshape(saida_m[2], [-1])), w)

            perda_pi = perda_pi_0 + perda_pi_k
            perda = perda_pi + coef_v * perda_v + coef_r * perda_r + coef_c * perda_c

        variaveis = (self.h.trainable_variables + self.g.trainable_variables
                     + self.f.trainable_variables)
        grads = tape.gradient(perda, variaveis)
        self.optimizer.apply_gradients(zip(grads, variaveis))
        return perda_pi, perda_v, perda_r, perda_pi_0, perda_c

    def _busca_reanalise(self):
        """A árvore do Reanalyse. É a **mesma** da coleta salvo se `reanalise_sims` pedir
        outro orçamento — e então ela é construída uma vez e guardada, porque um `MCTS`
        novo por chamada seria reconstruído `epochs_por_iter` vezes por iteração e
        re-semeado em cada uma.

        A `DinamicaAprendida` não é opcional aqui: sem ela a árvore percorreria o
        simulador real, que é o AlphaZero. É o tipo de troca silenciosa que não levanta
        exceção — só devolve outro algoritmo.
        """
        cfg = self.cfg
        if not cfg.reanalise_sims or cfg.reanalise_sims == cfg.num_simulations:
            return self.mcts
        if getattr(self, "_mcts_rea", None) is None:
            self._mcts_rea = MCTS(
                self._avaliar_oculto, board_size=cfg.board_size, gamma=cfg.gamma,
                num_simulations=cfg.reanalise_sims, c_puct=cfg.c_puct,
                fpu=cfg.fpu, q_normalizado=cfg.q_normalizado, desempate=cfg.desempate,
                dinamica=DinamicaAprendida(self._passo_dinamica),
                rng=np.random.default_rng(cfg.seed + 3))
        return self._mcts_rea

    def _reanalisar(self, idx):
        """Refaz a busca com a rede **atual** sobre observações guardadas e reescreve o
        alvo de política do passo 0, no buffer.

        Duas escolhas que merecem estar escritas:

        * **Sem ruído de Dirichlet.** O ruído da raiz existe para explorar durante a
          geração de dados; aqui o que se produz é um alvo. A consequência é real e vale
          nomear: um buffer meio refrescado carrega **duas distribuições de alvo**, uma
          sorteada e uma determinística. Qual das duas é mais aguda depende do estado do
          treino — com a rede treinada, cujo prior já é agudo, o ruído espalha e o refeito
          sai mais afiado; com a rede recém-iniciada, cujo prior é quase uniforme, um
          sorteio de `Dir(1,1,1)` (máximo esperado ~0,61) é mais agudo que ela e a direção
          se inverte. O que vale nos dois casos, e é o que o teste protege, é que o alvo
          refeito é **reprodutível**. Com a escrita de volta, o buffer converge para ele.
        * **Só o passo 0.** É o único cuja observação o buffer guarda — e é o único que a
          métrica oficial mede, porque `politica()` age sobre a observação real (§2.31).
        """
        cfg = self.cfg
        visitas, _valores = self._busca(self._buf_obs[idx], self._buf_mask[idx],
                                        ruido=False, busca=self._busca_reanalise())
        # `temp_alvo <= 0` é o regime do braço `sem_alvo_cru`, em que o alvo é a
        # distribuição temperada que escolheu a ação. Ela depende do lance do episódio,
        # que o buffer não guarda — então aqui o alvo refeito é sempre a contagem crua.
        temp = cfg.temp_alvo if cfg.temp_alvo > 0 else 1.0
        self._buf_pi[idx, 0] = MCTS.politica_das_visitas(visitas, temp)
        return len(idx)

    def _aprender(self):
        cfg = self.cfg
        if self._cheio < cfg.batch_size:
            return None
        lr = cfg.lr
        if cfg.lr_final > 0:
            lr = self.linear(cfg.lr, cfg.lr_final)
            self.optimizer.learning_rate.assign(lr)
        saidas = []
        refeitos = 0
        probs = None
        if cfg.per > 0:
            p = np.power(self._buf_prio[:self._cheio] + 1e-6, cfg.per)
            soma = p.sum()
            # com o buffer recém-criado, ou num trecho em que busca e jogo concordaram
            # exatamente, `p` pode somar zero — e aí o sorteio proporcional não existe.
            # Cair para o uniforme é o comportamento certo, e silencioso de propósito.
            probs = (p / soma) if soma > 0 else None
        n_reanalise = int(round(cfg.reanalise * cfg.batch_size))
        for _ in range(cfg.epochs_por_iter):
            if probs is None:
                i = self.rng.integers(0, self._cheio, size=cfg.batch_size)
                w = np.ones(cfg.batch_size, np.float32)
            else:
                i = self.rng.choice(self._cheio, size=cfg.batch_size, p=probs)
                # `w = (1/(N·P))^β`, normalizado pelo máximo do lote — a mesma convenção
                # do `memory/replay.py` deste repositório. Sem normalizar, a escala da
                # perda passaria a depender de qual amostra caiu no lote.
                w = np.power(1.0 / (self._cheio * probs[i]), cfg.per_beta)
                w = (w / w.max()).astype(np.float32)
            # antes da leitura do lote, e escrevendo no buffer: o alvo refeito vale para
            # este passo de gradiente **e** para os sorteios futuros que caírem na mesma
            # linha. É o que faz a taxa de refresco compor em vez de se perder.
            if n_reanalise > 0:
                refeitos += self._reanalisar(i[:n_reanalise])
            p, v, r, p0, c = self._passo(
                tf.convert_to_tensor(self._buf_obs[i]),
                tf.convert_to_tensor(self._buf_mask[i]),
                tf.convert_to_tensor(self._buf_act[i]),
                tf.convert_to_tensor(self._buf_pi[i]),
                tf.convert_to_tensor(self._buf_z[i]),
                tf.convert_to_tensor(self._buf_r[i]),
                tf.convert_to_tensor(self._buf_vivo[i]),
                tf.convert_to_tensor(self._buf_cont[i]),
                tf.convert_to_tensor(w),
                cfg.coef_valor, cfg.coef_recompensa, cfg.coef_cont,
            )
            saidas.append((float(p), float(v), float(r), float(p0), float(c)))
        p, v, r, p0, c = (float(np.mean(x)) for x in zip(*saidas))
        return {"perda_pi": p, "perda_v": v, "perda_r": r, "lr": float(lr),
                # `perda_pi_0` é a que corresponde ao que a curva oficial mede;
                # `frac_pi_0` diz quanto dela sobrou dentro da soma
                "perda_pi_0": p0, "frac_pi_0": p0 / max(p, 1e-9),
                # a entropia cruzada da continuação. Fica no registro **sempre**, zero
                # quando a cabeça está desligada: é a coluna que separa "a cabeça não
                # aprendeu" de "a cabeça nem existia" ao ler uma curva meses depois.
                "perda_cont": c,
                # buscas gastas refazendo alvo — o custo do Reanalyse, contra as
                # `num_envs × rollout` da coleta, que é a régua para lê-lo
                "reanalises": refeitos,
                "atualizacoes": cfg.epochs_por_iter}

    def iterate(self):
        stats = self.collect()
        treino = self._aprender()
        if treino:
            stats.update(treino)
        # `AgentBase.train` incrementa `self.iteration` **depois** deste retorno, então
        # o contador visto aqui é o da iteração que acabou de rodar, base 0.
        self._desde_alvo = getattr(self, "_desde_alvo", 0) + 1
        if self.h_alvo is not None and self._desde_alvo >= self.cfg.rede_alvo:
            self._sincroniza_alvo()
            self._desde_alvo = 0
        return stats

    # ---------------------------------------------------------------- checkpoint
    def modelos_extra(self):
        """As três redes, para que a pasta da execução **contenha a busca**.

        Este é o mesmo defeito do §1.4 da revisão, que lá custou um DreamerV3 cujo
        `.keras` era um ator sem modelo do mundo — e que aqui ficou sem conserto por três
        execuções. `AgentBase.copiar_modelos` leva para `runs/.../modelos/` o
        `<algo>_<tag>.keras` e o `.npz` ao lado dele, e nada mais. O `.keras` do MuZero é
        `self.model`, que é `h`+`f` **compostos** (ver `_modelo_politica`): serve para a
        política pura, que é a curva oficial, e não serve para a busca, porque a árvore
        percorre `g`.

        A consequência é que a coluna **com busca** das três execuções gravadas é
        impossível de medir depois do treino: `g` só existia em `cfg.ckpt_dir`, que no
        Colab, no Kaggle e no Databricks morre com a sessão. `runs/muzero/*/seed0` tem
        `busca: null` por isso, e não por ninguém ter esquecido de rodar
        `tools/coluna_busca.py`.

        Com as três aqui, `salvar()` grava os pesos num `<tag>.npz` que viaja junto do
        `.keras` e `retomar()` reconstrói a busca inteira a partir da pasta da execução.
        """
        return {"h": self.h, "g": self.g, "f": self.f}

    def salvar(self, tag="last"):
        for nome, rede in (("h", self.h), ("g", self.g), ("f", self.f)):
            rede.save(os.path.join(self.cfg.ckpt_dir,
                                   f"{self.algo}_{tag}_{nome}.keras"))
        super().salvar(tag)

    def retomar(self, tag="last", verbose=True):
        """Retoma dos três `.keras` quando eles existem; do `.npz` quando não.

        Os dois caminhos importam e são diferentes. Os `.keras` completos são a retomada
        **na mesma máquina**, e trazem a arquitetura junto. O `.npz` é a retomada a partir
        da pasta de uma execução que acabou noutro lugar — só os pesos, encaixados nas
        redes que o `__init__` já construiu a partir do config. É esse segundo caminho que
        o `tools/coluna_busca.py` usa, e não tê-lo era o que tornava a coluna com busca
        impossível de medir fora da sessão de treino.
        """
        caminhos = {n: os.path.join(self.cfg.ckpt_dir, f"{self.algo}_{tag}_{n}.keras")
                    for n in ("h", "g", "f")}
        if all(os.path.exists(c) for c in caminhos.values()):
            self.h = keras.models.load_model(caminhos["h"])
            self.g = keras.models.load_model(caminhos["g"])
            self.f = keras.models.load_model(caminhos["f"])
            self._mp = None
        return super().retomar(tag, verbose=verbose)
