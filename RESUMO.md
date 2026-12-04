# 🐍 snake-arena — Resumo Técnico e Arquitetural do Repositório

> **Documento de Referência Primária para Inteligências Artificiais e Novos Desenvolvedores**  
> *Versão atualizada em Setembro de 2026*  
> Autor: [Victor Neves (@voaneves)](https://github.com/voaneves) | Licença: MIT

---

## Sumário Executivo

O **`snake-arena`** é um benchmark científico de Reinforcement Learning (RL) de rigor acadêmico, totalmente reprodutível, desenvolvido sobre o jogo Snake. Todos os algoritmos são implementados em **Keras 3** (com backend TensorFlow ≥ 2.20), executados no mesmo ambiente vetorizado em NumPy puro (`VecSnake`), avaliados sob o mesmo protocolo estatístico e plotados lado a lado no mesmo gráfico comparativo.

O repositório unifica mais de meia década de pesquisa (2018–2026), corrigindo vícios conceituais e estruturais de implementações legadas de RL, e estabelece um padrão onde nenhuma curva de aprendizado compete na arena oficial sem cumprir estritamente o **Contrato de Comparabilidade**.

Atualmente, o projeto conta com:
- **14 algoritmos principais implementados do zero** em Keras 3 (cobrindo Q-learning clássico, Actor-Critic, Gradiente Natural de 2ª ordem, Busca em Árvore/MCTS, Modelos do Mundo e Abstração Temporal).
- **26 notebooks autocontidos** (`.ipynb`) compatíveis com Google Colab (GPU T4 gratuita), Kaggle (execução headless) e máquinas locais.
- **749 testes unitários e de integração** automatizados via `pytest`, cobrindo desde invariantes de espaço de observação até equivalências numéricas bit a bit de algoritmos de 2ª ordem.
- **Resultados empíricos consolidados** de milhares de horas de GPU registradas em `runs/`, com tabelas e curvas geradas automaticamente via linha de comando (`python -m snakeai.arena --all`).

---

## 1. Origem Histórica e os 3 Bugs do Ambiente Legado

Entre 2018 e 2023, o autor acumulou dezenas de notebooks de Snake com RL espalhados pelos repositórios [`snake-on-pygame`](https://github.com/voaneves/snake-on-pygame) e [`colab-rl`](https://github.com/voaneves/colab-rl). As curvas saturavam precocemente e nenhuma comparação entre métodos era confiável. A autópsia do código legado revelou três defeitos fundamentais no ambiente:

1. **A cabeça da cobra sumia da observação**: No método `state()`, a coordenada da cabeça era desenhada e, imediatamente depois, sobrescrita pelo laço que desenhava o corpo. A rede neural convolucional enxergava uma massa disforme e nunca aprendia a orientação do olhar da cobra.
2. **Recompensa não-estacionária**: Comer uma fruta concedia recompensa proporcional ao `+comprimento` atual (4, 5, 6, ..., 30), enquanto morrer penalizava em `-1`. A escala do valor-alvo de Q explodia à medida que o episódio progredia, desestabilizando o treinamento.
3. **A heurística de segurança destruía a topologia espacial**: O cálculo de perigo imediato escrevia três flags booleanas na última linha da matriz do tabuleiro, corrompendo a representação espacial antes da convolução.

Além disso, usava-se uma representação ordinal em canal único (`comida=1 < corpo=2 < cabeça=3`), forçando a convolução a tratar categorias distintas como grandezas contínuas.

O **`snake-arena`** nasceu para substituir esse legado, mantendo o histórico de 2019 preservado em [`legacy/`](legacy/) e [`results/legacy/`](results/legacy/) apenas para registro histórico.

---

## 2. O Contrato de Comparabilidade (Invariantes do Benchmark)

Para evitar que configurações ad-hoc criem ilusões de superioridade algorítmica, nenhuma execução é exibida na arena principal se violar qualquer ponto do contrato a seguir:

| Item | Especificação Fixa do Contrato | Motivação Técnica |
|---|---|---|
| **Ambiente** | `VecSnake` (NumPy puro, vetorizado, sem Pygame) | Alto throughput (~286.000 passos/segundo), determinístico e sem dependência gráfica. |
| **Tabuleiro** | Matriz 10 × 10, fome inicial de 100 passos | Espaço finito com teto bem definido. Relógio de fome dinâmico: `100 + 2 * comprimento`. |
| **Observação** | Tensor `(10, 10, 5)` no formato `channels_last` | 5 canais: 1: corpo, 2: cabeça, 3: decaimento de cauda, 4: comida, 5: comprimento normalizado. |
| **Ações** | 3 ações relativas (0: esquerda, 1: reto, 2: direita) | Egocêntricas em relação à cabeça; protegidas por **máscara de morte imediata** (evita colisão suicida óbvia no passo seguinte). |
| **Recompensas** | `+1` (comida), `-1` (morte), `0` (passo normal) | Escala unitária estacionária. Shaping potencial decai linearmente a zero nos primeiros 25% do treino (1,25M passos). |
| **Métrica Oficial**| `score` = maçãs comidas (inicia em 0) | **Nunca usar comprimento da cobra.** Teto teórico perfeito num 10×10 com corpo inicial 3 é **97**. |
| **Piso Aleatório** | **1,21 ± 0,06** (política aleatória com máscara) | Medido em 1.000 episódios × 5 sementes, com amostragem balanceada entre ambientes para eliminar viés de episódios curtos. |
| **Orçamento** | **5.000.000 de passos de ambiente** | Fixado em passos de simulação (`steps`), nunca em episódios (episódios premiam agentes que morrem rápido). |
| **Protocolo de Avaliação** | 1.000 episódios greedy (`seed=123`), sem filtro | Avalia a política pura aprendida. O filtro de flood-fill/espaço livre é pós-processamento e é reportado em coluna separada. |
| **Sementes** | 3 sementes oficiais por algoritmo (0, 1 e 2) | Curva oficial da arena plota a **mediana** das sementes (com intervalo interquartil IQR como banda). |
| **Registro** | `runs/<algo>/<variante>/seed<N>/history.json` | Esquema rígido e imutável validado automaticamente por [`snakeai/record.py`](snakeai/record.py). |

> [!IMPORTANT]
> Se um experimento modificar o tabuleiro, alterar a observação (ex.: canal extra de fome) ou mudar o sistema de recompensa, o arquivo de configuração deve receber obrigatoriamente `comparable=False`. O validador do repositório excluirá automaticamente a curva do ranking oficial da arena, documentando o motivo da exclusão.

---

## 3. Arquitetura do Sistema e o Princípio da "Fonte Única de Verdade"

O repositório é projetado sob uma regra estrita de engenharia de software para pesquisa:

$$\text{Código em } \texttt{snakeai/} \xrightarrow{\quad\texttt{tools/gerar\_notebooks.py}\quad} \text{Notebooks autocontidos em } \texttt{notebooks/}$$

```
snake-arena/
├── snakeai/                      # A FONTE ÚNICA DE VERDADE (Código Python modular)
│   ├── env/                      # VecSnake vetorizado e renderizador de GIF
│   ├── nets/                     # Troncos (ResNet, NFNet, Classic CNNs) e Cabeças (Dueling, Noisy, C51)
│   ├── agents/                   # Os 14 agentes implementados sobre BaseAgent
│   ├── memory/                   # Replay buffer uniforme, PER (Sum-Tree), Trajetórias, Sequências
│   ├── search/                   # MCTS canônico compartilhado (AlphaZero / MuZero)
│   ├── kfac.py                   # K-FAC, EK-FAC e SINGD em Keras 3 puro
│   ├── bandit.py                 # Multi-Armed Bandit UCB não-estacionário com desconto (LBC / MEME)
│   ├── otimizadores.py           # Otimizadores de primeira ordem (Adam, AdamW, RMSprop, Lion, SGD)
│   ├── eval.py                   # Motor de avaliação (1.000 episódios greedy) e veredictos
│   ├── record.py                 # Serialização de history.json e validador do contrato
│   ├── plataforma.py             # Detecção de ambiente (Colab, Kaggle, Local) e persistência
│   ├── arena.py                  # CLI da arena (`python -m snakeai.arena --all`)
│   ├── plot.py                   # Geração de gráficos de curvas, custo e vitórias
│   └── export.py                 # Exportação segura para .keras e TFLite
├── notebooks/                    # 26 Notebooks gerados automaticamente (NÃO editar o núcleo aqui!)
├── docs/                         # Documentação técnica profunda, autópsias e referências bibliográficas
├── tools/                        # Scripts utilitários (gerador de notebooks, tabelas de parâmetros, etc.)
├── runs/                         # Registros experimentais versionados (history.json, curvas e GIFs)
├── models/                       # Checkpoints dos modelos treinados (pesos publicados via Releases)
├── legacy/                       # 13 notebooks antigos congelados com diagnóstico de falha
├── results/legacy/               # Séries temporais históricas convertidas do ecossistema de 2019
└── tests/                        # 749 testes automatizados com pytest
```

### O Mecanismo de Injeção de Código nos Notebooks
Os notebooks `.ipynb` são feitos para abrir e rodar no Colab ou Kaggle com **zero comandos de setup** (sem `git clone` e sem `pip install`). O script [`tools/gerar_notebooks.py`](tools/gerar_notebooks.py) injeta os módulos de `snakeai/` diretamente no cabeçalho de cada notebook entre marcadores (`# ==== GERADO A PARTIR DO PACOTE ====`).
- Se alguém modificar o código em `snakeai/`, deve rodar `python tools/gerar_notebooks.py`.
- Se alguém tentar editar a cópia dentro do `.ipynb`, o teste automatizado [`tests/test_notebooks.py`](tests/test_notebooks.py) falha imediatamente no CI, garantindo que nunca ocorra divergência oculta entre notebooks e pacote.

---

## 4. Catálogo dos 14 Algoritmos Principais

Todos os agentes herdam de [`snakeai.agents.base.BaseAgent`](snakeai/agents/base.py) e utilizam tensores Keras 3.

```
                                  ┌── 02_dqn.ipynb (DQN Unificado: ER, PER, Double, Dueling, Noisy, C51)
                     ┌── Q-Value ─┼── 03_rainbow.ipynb (Rainbow: Data-Efficient n_steps=20)
                     │            └── 13_meme.ipynb (MEME: Agent57 200x mais rápido)
                     │
                     │            ┌── 04_a2c.ipynb (A2C: Controle síncrono t_max=5)
                     ├── Policy ──┼── 01_ppo.ipynb (PPO: Baseline On-policy, Clipping, GAE)
                     │   Gradient └── 05_acer.ipynb (ACER: Off-policy, Retrace, Trust Region)
                     │
Família de           │            ┌── 08_acktr.ipynb (ACKTR: K-FAC Curvatura de 2ª ordem)
Algoritmos ──────────┼── Natural ─┼── 12_acektr.ipynb (ACEKTR: EK-FAC Autovalores medidos)
                     │   Gradient └── 14_asingd.ipynb (ASINGD: Gradiente estruturado livre de inversão)
                     │
                     │            ┌── 06_alphazero.ipynb (AlphaZero: MCTS + Simulador exato)
                     ├── Model ───┼── 07_muzero.ipynb (MuZero: MCTS + Modelo do mundo aprendido)
                     │   & Tree   └── 09_dreamerv3.ipynb (DreamerV3: RSSM Categórico + Sonho latente)
                     │
                     └── Temporal ┌── 10_lbc.ipynb (LBC: Mistura Boltzmann + Bandit UCB)
                         & Options└── 11_soap.ipynb (SOAP: Opções discretas + Vantagem GOA)
```

### Detalhamento Algorítmico

1. **PPO (Proximal Policy Optimization)** (`01_ppo.ipynb`):
   - A régua de calibração do repositório. Usa rollouts paralelos, GAE($\lambda$), clipping simétrico da razão de probabilidades e parada antecipada adaptativa por divergência KL. Mediana de **81,50**.
2. **DQN (Deep Q-Network Unificado)** (`02_dqn.ipynb`):
   - Motor unificado que suporta flags combináveis: Double Q-learning, Dueling, Prioritized Replay (Sum-Tree), Noisy Networks, n-step returns e C51 distribucional. Baseline clássico atinge **47,11**.
3. **Rainbow** (`03_rainbow.ipynb`):
   - Combinação das seis melhorias do DQN.  
   - **Descoberta Crítica**: Com o padrão clássico do Atari (`n_steps=3`), o score colapsa para **0,57** com 100% de mortes por fome (o agente aprende a andar em círculos para evitar colisão). Com `n_steps=20` (Data-Efficient Rainbow), o algoritmo atinge **65,43** e decola já em ~700k passos.
4. **A2C (Advantage Actor-Critic)** (`04_a2c.ipynb`):
   - Actor-Critic síncrono com $t_{\max}=5$, servindo como controle experimental direto para o PPO e para os métodos de gradiente natural. Mediana de **69,61**.
5. **ACER (Actor-Critic with Experience Replay)** (`05_acer.ipynb`):
   - Combina replay off-policy, estimador Retrace($\lambda$), truncamento de Importance Sampling com correção de viés e região de confiança sobre a política média. Reescrito em Keras 3, atinge **77,84**.
6. **AlphaZero** (`06_alphazero.ipynb`):
   - Combina redes convolucionais com Monte Carlo Tree Search (MCTS) sobre o simulador exato do ambiente.
   - **Descoberta Crítica ([`docs/BUSCA_DEGENERADA.md`](docs/BUSCA_DEGENERADA.md))**: Identificou o colapso clássico do PUCT quando o valor acumulado é positivo. Com 11 correções implementadas, a rede pura atinge **81,91** e o agente com busca (32 simulações por jogada) atinge impressionantes **94,86** (perto do limite teórico de 97).
7. **MuZero** (`07_muzero.ipynb`):
   - Planejamento com MCTS sobre uma dinâmica latente aprendida (representação, dinâmica recursiva e predição). Responde à pergunta científica: *"qual é o custo de performance de não possuir o simulador exato?"*. Atinge pico de **66,05**.
8. **ACKTR (Actor-Critic with Kronecker-factored Trust Region)** (`08_acktr.ipynb`):
   - Gradiente natural de segunda ordem implementado em Keras 3 via K-FAC ([`snakeai/kfac.py`](snakeai/kfac.py)) para camadas densas e convoluções (KFC).
   - **Descoberta Crítica**: Empata em desempenho com o PPO (~78 a 85) consumindo apenas **1,6% do orçamento de gradiente** (610 atualizações de peso vs 38.273 do PPO), executando em ~30 minutos.
9. **DreamerV3** (`09_dreamerv3.ipynb`):
   - Modelo de mundo com espaço de estados recorrente discreto (RSSM categórico), symlog scaling e two-hot target. O ator e o crítico são treinados 100% no "sonho" gerado pelo modelo latente.
10. **LBC (Learnable Behavior Control)** (`10_lbc.ipynb`):
    - Exploração aprendida e adaptativa guiada por um bandit UCB não-estacionário sobre uma população de políticas com diferentes horizontes de desconto $\gamma$, atualizadas com V-trace (IMPALA).
11. **SOAP (Sequential Option Advantage Propagation)** (`11_soap.ipynb`):
    - Arcabouço de opções discretas que calcula a Vantagem de Opção Generalizada (GOA).
    - **Resultado Campeão**: É o atual **campeão sem busca** da arena, com mediana de **85,55**, menor dispersão ($\pm 0,89$) e recorde de **72,7% de tabuleiros completamente fechados**. As opções, porém, colapsaram nas três sementes ([`docs/SOAP.md`](docs/SOAP.md) §6): o resultado não vem de memória discreta.
12. **ACEKTR (ACKTR com EK-FAC)** (`12_acektr.ipynb`):
    - Substitui a aproximação de autovalores em produto tensorial do K-FAC pela **medição empírica direta** dos autovalores da curvatura (Eigenbasis K-FAC), atingindo mediana de **80,02**.
13. **MEME (Memory-based Exploration / Agent57 200x Faster)** (`13_meme.ipynb`):
    - Implementação fiel do paper da DeepMind de 2022 com 7 correções: bootstrap online em região de confiança, Soft Watkins Q($\lambda$), normalização do erro de TD, mistura cruzada de dados, tronco NFNet sem normalização, perda combinada e destilação de política.
14. **ASINGD (Structured Inverse-Free Natural Gradient)** (`14_asingd.ipynb`):
    - Gradiente natural estruturado sem inversões matriciais e livre de cálculo de autovalores, otimizando camadas densas e convolucionais com estabilidade numérica estrita.

---

## 5. Tabela Consolidada de Resultados da Arena Oficial

Dados oficiais extraídos dos registros em `runs/`, validados segundo o protocolo de 1.000 episódios greedy na semente 123 (teto teórico = 97):

| Algoritmo | Arquitetura | Parâmetros | Sementes | Passos | Score (Last) | Melhor Ckpt | Com Busca | Passos até 40 | Tempo (h) | Tabuleiro Cheio (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SOAP** | `resnet_small` | 300.036 | 3 | 5,01M | **85,55** | 89,22 | — | 753.664 | 0,4 | **72,7%** |
| **AlphaZero** | `resnet_small` | 180.464 | 3 | 5,00M | **81,91** | 84,05 | **94,86** *(32 sims)* | 750.592 | 7,1 | 67,3% |
| **PPO** | `resnet_small` | 180.464 | 3 | 5,01M | **81,50** | 81,98 | — | 802.816 | 0,9 | 61,4% |
| **ACEKTR** | `resnet_small` | 180.464 | 3 | 5,00M | **80,02** | 80,38 | — | 1.507.328 | 0,3 | 49,8% |
| **ACKTR** | `resnet_small` | 180.464 | 3 | 5,00M | **78,13** | 85,84 | — | 1.277.952 | 0,5 | 60,7% |
| **ACER** | `resnet_small` | 334.878 | 3 | 5,00M | **77,84** | 85,77 | — | 1.251.328 | 1,4 | 13,0% |
| **A2C** | `resnet_small` | 180.464 | 3 | 5,00M | **69,61** | 72,94 | — | 2.501.120 | 0,3 | 2,2% |
| **Rainbow** | `resnet_small` | 1.196.648 | 3 | 5,00M | **65,43** | 70,51 | — | 2.250.240 | 4,0 | 12,0% |
| **MuZero** | `resnet_small` | 154.608 | 1 | 5,00M | **49,26** | 66,05 | — | 1.500.160 | 6,8 | 0,1% |
| **DQN (Base)** | `resnet_small` | 333.475 | 3 | 5,00M | **47,11** | 51,79 | — | 3.500.032 | 1,9 | 0,0% |
| **LBC (Corrigido)**| `resnet_small` | 286.896 | 1 | 5,01M | **38,82** | 38,82 | — | não atingiu | 0,2 | 0,0% |
| *Piso Aleatório* | — | — | — | 0 | **1,21** | — | — | — | — | 0,0% |

### Principais Conclusões Científicas

1. **SOAP supera o PPO, mas não por causa das opções**: elas colapsaram ([`docs/SOAP.md`](docs/SOAP.md) §6), e a causa da diferença ainda não foi isolada. Sua pior semente (85,12) supera a melhor semente do PPO (82,32) e fecha quase três quartos de todas as partidas jogadas (72,7%).
2. **Planejamento Exato domina o Regime de Poucos Dados**: O AlphaZero atinge 94,86 com busca de 32 simulações, demonstrando que em ambientes de informação perfeita e alta velocidade (~286k passos/s), a busca em árvore sobre o simulador é ordens de grandeza mais eficaz do que aproximar a dinâmica em redes profundas.
3. **Gradiente Natural (2ª Ordem) é 60× mais eficiente em Gradientes**: ACKTR e ACEKTR igualam o desempenho do PPO usando ~610 passos de gradiente contra ~38.300 do PPO, reduzindo drasticamente a dependência de dados para atualização de pesos.
4. **Por que o 6º Canal de Fome Fracassa ([`docs/CANAL_DE_FOME.md`](docs/CANAL_DE_FOME.md))**: Tentar tornar a observação markoviana injetando o relógio da fome como um canal visual 2D estático causou queda de 7,8 pontos de score em relação ao baseline de 5 canais. A convolução trata o canal como informação espacial, gerando ruído destrutivo.

---

## 6. O Ecossistema de Notebooks e Ablações

Além dos notebooks principais (`01` a `14`), o repositório mantém ablações científicas registradas para isolar efeitos específicos:

- **`87_lbc_bala_de_platina.ipynb` & `89_lbc_bala_de_ouro.ipynb`**: Experimentos de horizonte estendido ($\gamma = 0,999$), shaping prolongado e entropia decrescente para forçar o LBC a romper o patamar de 90 pontos.
- **`88_muzero_bala_de_ouro.ipynb`**: Correções de ponto cego letal, máscara latente e alinhamento com AlphaZero.
- **`90_lbc_populacao.ipynb`**: Ablações sistemáticas de diversidade de políticas e sensibilidade ao bandit UCB.
- **`92_muzero_ablacoes.ipynb`**: Estudo dos passos de unroll (5 vs 10) e normalização de gradientes no desenrolar latente.
- **`93_alphazero_ablacoes.ipynb`**: 17 braços experimentais desativando individualmente cada uma das 11 correções do PUCT.
- **`94_rainbow_nstep3.ipynb`**: Prova cabal do colapso do n-step canônico do Atari em Snake (0,57 pontos).
- **`95_a2c_orcamento_esparso.ipynb` & `96_ppo_orcamento_esparso.ipynb`**: Isolamento do impacto da frequência de atualizações de gradiente versus dados coletados.
- **`97_ppo_canal_de_fome.ipynb`**: Estudo do impacto negativo da representação visual do relógio da fome.
- **`98_acktr_ablacoes.ipynb`**: Diagnóstico e calibração da divergência KL e região de confiança no K-FAC.
- **`99_ablacoes.ipynb`**: Eixo ortogonal variando arquitetura (`cnn2`, `cnn3`, `cnn4`, `resnet_tiny`, `resnet_small`, `resnet_base`) e otimizadores (`Adam`, `AdamW`, `RMSprop`, `Lion`, `SGD`).

---

## 7. Mapeamento da Documentação Especializada (`docs/`)

Para investigar aspectos técnicos aprofundados, consulte os documentos correspondentes em [`docs/`](docs/):

- [`docs/COMPARABILITY.md`](docs/COMPARABILITY.md): Definição exata do contrato de comparabilidade, regras de descarte e validação.
- [`docs/RESULTADOS.md`](docs/RESULTADOS.md): Tabela de benchmark completa e não resumida gerada pelo script de arena.
- [`docs/REFERENCIAS.md`](docs/REFERENCIAS.md): Bibliografia acadêmica exaustiva, mapeando cada paper aos arquivos e testes correspondentes.
- [`docs/BUSCA_DEGENERADA.md`](docs/BUSCA_DEGENERADA.md): Análise matemática do colapso do PUCT e as correções do AlphaZero.
- [`docs/EKFAC.md`](docs/EKFAC.md): Fundamentação teórica do Eigenbasis K-FAC e análise comparativa contra o K-FAC.
- [`docs/SOAP.md`](docs/SOAP.md): Formulação do arcabouço de opções, cálculo da vantagem GOA e diagnóstico de colapso de opções.
- [`docs/LBC.md`](docs/LBC.md): Autópsias das execuções do LBC, identificação de políticas mortas e ajustes do bandit.
- [`docs/DREAMERV3.md`](docs/DREAMERV3.md): Detalhamento do modelo RSSM, two-hot symlog e análise da primeira execução de teste.
- [`docs/ORCAMENTO_DE_GRADIENTE.md`](docs/ORCAMENTO_DE_GRADIENTE.md): Estudo do impacto da densidade de passos de gradiente por dado observado.
- [`docs/PROCEDENCIA.md`](docs/PROCEDENCIA.md): Garantias criptográficas de integridade e rastreabilidade entre código e resultados.
- [`docs/REVISAO_ALGORITMOS.md`](docs/REVISAO_ALGORITMOS.md): Revisão linha a linha das 14 implementações e histórico detalhado de correções.

---

## 8. Guia Rápido de Comandos Operacionais

### 1. Testes Automatizados
```bash
# Rodar todos os 749 testes (tempo estimado: ~6 min em CPU moderna)
pytest -q

# Testar um módulo específico (ex.: integridade matemática do K-FAC)
pytest tests/test_kfac.py -v
```

### 2. Sincronização dos Notebooks
```bash
# Verificar se algum notebook diverge do pacote (obrigatório antes de commits)
python tools/gerar_notebooks.py --check

# Regenerar todos os 26 notebooks a partir de snakeai/
python tools/gerar_notebooks.py
```

### 3. Atualizar a Arena e Gráficos
```bash
# Lê todos os history.json em runs/, valida o contrato e regera docs/RESULTADOS.md e assets/*.png
python -m snakeai.arena --all
```

### 4. Treinamento Local via Python
```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

from snakeai.agents import PPO, PPOConfig

config = PPOConfig(seed=0, net="resnet_small", total_steps=5_000_000)
agente = PPO(config)
agente.train()  # Executa, salva checkpoints, gera history.json, curva.png e GIFs
```

---

## 9. Regras Invioláveis para Agentes de IA e Assistentes de Código

Se você for uma Inteligência Artificial operando neste repositório:

1. **JAMAIS modifique código dentro das células dos notebooks `.ipynb`**: Qualquer alteração em algoritmos, ambiente, redes ou avaliação deve ser feita nos arquivos `.py` dentro de [`snakeai/`](snakeai/). Em seguida, execute `python tools/gerar_notebooks.py` para sincronizar os notebooks.
2. **Respeite o Contrato de Comparabilidade**: Não altere dimensões do tabuleiro (10x10), canais de observação (5 canais), conjunto de ações (3 relativas com máscara) ou a métrica oficial (score de frutas comidas, nunca comprimento).
3. **Mantenha o Backend TensorFlow Explícito**: Sempre garanta que `os.environ["KERAS_BACKEND"] = "tensorflow"` seja invocado antes de importar `keras`. O layout de imagem deve ser estritamente `channels_last`.
4. **Preserve a Integridade de Exportação TFLite**: Lembre-se de que `TFLiteConverter.from_concrete_functions` em Keras 3 não serializa pesos corretamente. Use sempre `model.export(dir, format="tf_saved_model")` seguido da conversão.
5. **Não Invente Dados na Arena**: Nunca preencha tabelas de resultados ou crie arquivos `history.json` sintéticos. Toda entrada em `runs/` deve provir de uma execução real e verificável.
