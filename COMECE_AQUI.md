# Comece Aqui — Guia Operacional de Inicialização

> **Estado atualizado em Setembro de 2026**  
> Para uma visão técnica, arquitetural e conceitual completa do projeto, consulte o [**`RESUMO.md`**](RESUMO.md). Para a documentação exaustiva e detalhes matemáticos, consulte o [**`README.md`**](README.md).

Este documento é o roteiro prático e direto para quem acabou de abrir o repositório — seja você um desenvolvedor humano ou um agente de inteligência artificial. Ele explica exatamente o estado atual do projeto e como operá-lo.

---

## 1. Entendendo o Estado Atual do Projeto

- **Código e Testes**: 100% implementado e testado. São **14 algoritmos principais** e **749 testes unitários e de integração** automatizados.
- **Resultados do Benchmark**: O benchmark **já foi rodado para a maioria dos algoritmos** e está consolidado na arena ([`docs/RESULTADOS.md`](docs/RESULTADOS.md)).
- **Líderes Atuais**:
  - **SOAP (`11_soap.ipynb`)**: Campeão sem busca (**85,55** de mediana, pior semente acima da melhor do PPO, **72,7%** de vitórias).
  - **AlphaZero (`06_alphazero.ipynb`)**: Campeão absoluto com MCTS de 32 simulações (**94,86**, próximo ao score perfeito de 97).
  - **ACKTR / ACEKTR (`08_acktr.ipynb` / `12_acektr.ipynb`)**: Igualam o PPO (~80) consumindo apenas 1,6% do orçamento de gradiente.
- **O que ainda falta treinar (Fila de Execução)**:
  - **DreamerV3 (`09_dreamerv3.ipynb`)**: 3 sementes completas no orçamento oficial.
  - **MEME (`13_meme.ipynb`)**: Treino oficial das 3 sementes.
  - **Sementes adicionais**: Completar a 3ª semente do MuZero e as variantes de ponta do LBC (`87_lbc_bala_de_platina.ipynb`).

---

## 2. Como Rodar os Testes Localmente (2 minutos)

Para garantir que o ambiente local e as dependências estão íntegros:

```powershell
# 1. Ativar o ambiente com as dependências instaladas
pip install -r requirements.txt

# 2. Executar a suíte completa de testes (749 testes)
pytest -q
```

A suíte roda em ~6 minutos em CPU moderna. Se algum teste falhar, a mensagem indicará a invariante exata que foi violada.

---

## 3. Como Treinar: Execução dos Notebooks no Colab e Kaggle

Cada notebook em [`notebooks/`](notebooks/) é **100% autocontido**: o código do pacote [`snakeai/`](snakeai/) já vem embutido no arquivo. **Não clone o repositório nem rode `pip install` dentro do Colab/Kaggle.** Basta abrir o `.ipynb` e executar.

O mesmo arquivo roda no **Google Colab**, no **Kaggle** e na máquina local, detectando automaticamente a plataforma via [`snakeai/plataforma.py`](snakeai/plataforma.py).

### Colab vs. Kaggle: Qual Usar?

| Recurso | Google Colab | Kaggle (Recomendado para treinos longos) |
|---|---|---|
| **Acelerador** | `Runtime → Change runtime type → GPU (T4)` | `Settings → Accelerator → GPU T4 x2` |
| **Persistência** | Google Drive (`/content/drive/MyDrive/snake-arena/`) | `/kaggle/working/` (automático) |
| **Execução sem aba aberta** | Não (cai por inatividade se desconectar) | **Sim (Save Version → Save & Run All)** — roda headless e gera artefato versionado |
| **Retomada de Checkpoint** | Monta o Drive e retoma automaticamente da pasta | *Add Input → Your Work → Notebook Output* apontando para a execução anterior |
| **Download de Artefatos** | Disparado na última célula ou direto do Drive | Aba **Output** da versão (disponível com a aba fechada) |

### Ordem Sugerida de Execução (Prioridade de Treino)

Para preencher as lacunas restantes ou reproduzir o benchmark, siga esta ordem de retorno sobre o tempo computacional:

| Prioridade | Notebook | Objetivo / Por quê |
|:---:|---|---|
| **1** | [`09_dreamerv3.ipynb`](notebooks/09_dreamerv3.ipynb) | **Pendente de linha na arena.** Comece com `preset="dreamer_tiny"` para verificar a convergência antes de alocar GPU para o treino completo. |
| **2** | [`13_meme.ipynb`](notebooks/13_meme.ipynb) | **Pendente de linha na arena.** Implementação completa do Agent57 200x mais rápido. |
| **3** | [`87_lbc_bala_de_platina.ipynb`](notebooks/87_lbc_bala_de_platina.ipynb) | Aposta mais refinada para levar o LBC ao clube dos 90+ com horizontes alinhados. |
| **4** | [`88_muzero_bala_de_ouro.ipynb`](notebooks/88_muzero_bala_de_ouro.ipynb) | Resolução do ponto cego letal e máscara latente no MuZero. |
| **5** | [`07_muzero.ipynb`](notebooks/07_muzero.ipynb) | Completar as sementes 1 e 2 da variante `unroll5` para fechar o trio de sementes oficial. |
| **6** | [`11_soap.ipynb`](notebooks/11_soap.ipynb) | O campeão atual (85,55). Rode para verificar a estabilidade do filtro de opções discretas. |
| **7** | [`06_alphazero.ipynb`](notebooks/06_alphazero.ipynb) | O campeão com busca (94,86). Use `num_simulations` entre 32 e 128. |
| **8** | [`01_ppo.ipynb`](notebooks/01_ppo.ipynb) | A régua canônica do repositório (81,50). |
| **9** | [`12_acektr.ipynb`](notebooks/12_acektr.ipynb) | EK-FAC em ação (80,02); compare diretamente contra o ACKTR. |
| **10** | [`08_acktr.ipynb`](notebooks/08_acktr.ipynb) | K-FAC clássico (78,13); atinge ~80 gastando apenas 1,6% dos gradientes do PPO. |
| **11** | [`05_acer.ipynb`](notebooks/05_acer.ipynb) | Actor-Critic off-policy com Retrace($\lambda$) (77,84). |
| **12** | [`03_rainbow.ipynb`](notebooks/03_rainbow.ipynb) | Topo da família DQN (65,43 com `n_steps=20`). |
| **13** | [`04_a2c.ipynb`](notebooks/04_a2c.ipynb) | O controle experimental clássico de primeira ordem (69,61). |
| **14** | [`02_dqn.ipynb`](notebooks/02_dqn.ipynb) | A base comparativa clássica (47,11). |
| **15** | [`14_asingd.ipynb`](notebooks/14_asingd.ipynb) | Gradiente natural estruturado livre de inversões de matriz. |
| **16** | [`99_ablacoes.ipynb`](notebooks/99_ablacoes.ipynb) | Ablação ortogonal varrendo redes (`resnet` vs `cnn`) e otimizadores (`Adam`, `Lion`, `SGD`, etc.). |

> [!NOTE]
> Cada algoritmo deve rodar **três vezes**, com `SEMENTE` em `0`, `1` e `2`. O contrato exige exatamente **5.000.000 de passos** (`total_steps`). O notebook emite um alerta caso o orçamento seja modificado.

---

## 4. Como Atualizar a Arena com Novos Resultados

Quando um notebook termina o treino:
1. Baixe o arquivo `.zip` ou a pasta da execução gerada (contendo `history.json`, `curva.png` e os GIFs do episódio).
2. Extraia o conteúdo na pasta correspondente em `runs/<algo>/<variante>/seed<N>/`.
3. No terminal da raiz do repositório, execute:

```powershell
python -m snakeai.arena --all
```

Este comando:
- Valida todos os registros de acordo com o Contrato de Comparabilidade.
- Descarta ou sinaliza execuções com `comparable=False`.
- Regenera as tabelas em [`docs/RESULTADOS.md`](docs/RESULTADOS.md).
- Regenera os gráficos comparativos em [`assets/arena_light.png`](assets/arena_light.png), `arena_dark.png`, `arena_tempo_light.png`, `arena_vitorias_light.png` e `arena_melhores_light.png`.

---

## 5. Como Fazer Alterações no Código Sem Quebrar o Repositório

> [!WARNING]
> **REGRA FUNDAMENTAL**: O código-fonte oficial reside exclusivamente dentro de [`snakeai/`](snakeai/). **NUNCA** faça edições manuais no código dos agentes, redes ou ambiente diretamente nas células dos notebooks `.ipynb`.

Se você alterar qualquer arquivo dentro de `snakeai/`:

1. **Propague as alterações para todos os 26 notebooks**:
   ```powershell
   python tools/gerar_notebooks.py
   ```
2. **Verifique se não houve descompasso**:
   ```powershell
   python tools/gerar_notebooks.py --check
   ```
3. **Rode os testes de regressão**:
   ```powershell
   pytest tests/test_notebooks.py
   ```

Se você editar uma célula dentro do `.ipynb` diretamente, o teste `test_notebooks.py` quebrará imediatamente para impedir que notebooks e pacote divirjam.

---

## 6. Onde Encontrar Cada Coisa (Mapa de Navegação)

- **Quer entender a motivação, arquitetura e contrato em detalhes?** Leia [**`RESUMO.md`**](RESUMO.md).
- **Quer conferir o ranking e estatísticas completas?** Veja [**`docs/RESULTADOS.md`**](docs/RESULTADOS.md).
- **Quer entender as correções matemáticas do AlphaZero?** Leia [**`docs/BUSCA_DEGENERADA.md`**](docs/BUSCA_DEGENERADA.md).
- **Quer entender por que o SOAP bateu o PPO?** Leia [**`docs/SOAP.md`**](docs/SOAP.md).
- **Quer ver a bibliografia com links arXiv de cada algoritmo?** Consulte [**`docs/REFERENCIAS.md`**](docs/REFERENCIAS.md).
- **Quer ver o código dos algoritmos?** Acesse a pasta [`snakeai/agents/`](snakeai/agents/).
- **Quer abrir os cadernos no Colab/Kaggle?** Acesse a pasta [`notebooks/`](notebooks/).
