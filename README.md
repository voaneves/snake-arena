<a id="top"></a>

<div align="center">

<p><strong>English</strong> · <a href="./README.pt-br.md" lang="pt-BR">Português (PT-BR)</a></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/logo/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/logo/logo-light.svg" />
  <img alt="Snake Arena logo: an S shaped like a snake path with a red dot for the food agents chase" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/logo/logo-light.svg" width="112" height="112" />
</picture>

<h1>Snake Arena</h1>

<p>
  <strong>Reproducible Reinforcement Learning benchmark comparing 14 algorithms playing Snake in pure Keras 3 and vectorized NumPy.</strong><br />
  <sub>One identical 10×10 environment, one 5M-step budget, zero cherry-picked curves</sub>
</p>

<p>
  <a href="https://voaneves.github.io/snake-arena/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/landing-dark.svg" /><img alt="View landing page" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/landing-light.svg" height="40" /></picture></a>
  <a href="#results"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/results-dark.svg" /><img alt="View results" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/results-light.svg" height="40" /></picture></a>
</p>

<p><sub>Need something like this? <a href="https://voaneves.com/en/#contact"><strong>Let's talk →</strong></a></sub></p>

<p>
  <a href="https://github.com/voaneves/snake-arena/actions/workflows/ci.yml"><img src="https://github.com/voaneves/snake-arena/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <a href="#results"><img src="https://img.shields.io/badge/benchmark-11%2F14_complete_(3_seeds)-B80000?style=flat-square" alt="Benchmark 11/14 Complete" /></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/tests-1%2C383_cases-0A0A0A?style=flat-square" alt="1,383 Test Cases" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-0A0A0A?style=flat-square" alt="MIT License" /></a>
</p>

<p>
  <a href="#why-this-benchmark">Why It Exists</a> ·
  <a href="#results">Results</a> ·
  <a href="#contract">Contract</a> ·
  <a href="#algorithms">14 Algorithms</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#keras3">Keras 3 Notes</a> ·
  <a href="#contact">Contact</a>
</p>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/brand/rule-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/brand/rule-light.svg" />
  <img alt="" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/brand/rule-light.svg" width="100%" />
</picture>

<a id="why-this-benchmark"></a>
## Overview &amp; Headline Findings

Compare Reinforcement Learning algorithms playing Snake on a shared NumPy simulator with unified rewards, step budgets, and deterministic evaluation.

> [!IMPORTANT]
> **Live Benchmark Status:** All **14 RL algorithms** are implemented from scratch in **Keras 3** (`tensorflow` backend), verified by **1,383 automated tests** and **25 self-contained Colab/Kaggle notebooks**. **11 of 14** algorithms have complete **3-seed** official 5M-step benchmarks; **3 of 14** (`DreamerV3`, `MuZero`, `LBC`) hold partial runs (`<3` seeds) awaiting remaining seeds. Every metric below comes straight from [`docs/RESULTADOS.md`](docs/RESULTADOS.md)[^1].

<p align="center">
  <a href="#results">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_dark.png" />
      <img src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_light.png" alt="Score curves across environment steps for all 14 RL algorithms grouped by family, plus 2019 legacy baselines" width="100%" />
    </picture>
  </a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_vitorias_dark.png" />
    <img src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_vitorias_light.png" alt="Episode termination breakdown across 1,000 evaluation episodes per algorithm: full board (win), collision, or starvation" width="75%" />
  </picture>
</p>

Most RL Snake repositories compare numbers across mismatched boards, reward scales, episode budgets, and simulator bugs. Auditing 13 legacy notebooks (archived in [`legacy/`](legacy/) and [`results/legacy/`](results/legacy/)) uncovered three silent environment defects: a vanishing head coordinate overwritten inside the body loop, non-stationary `+length` rewards, and non-spatial booleans overwriting the bottom image row. **`snake-arena` fixes all three** inside `VecSnake` (`~286k steps/s`, headless pure NumPy).

### SOAP Beats PPO Without Seed Overlap

`SOAP` (`85.55` median, `±0.89` spread, **72.7% full boards**) beats `PPO` (`81.50`, `±3.45`, `61.4%` wins) cleanly with zero overlap between individual seeds (`85.12–86.00` vs `<=82.32`). Because `SOAP(n_options=1)` reduces identically to `PPO` in [`tests/test_soap.py`](tests/test_soap.py), discrete latent options isolate memory of the hidden starvation clock (where a 6th hunger channel failed at `comparable=False`).

### Lookahead Reaches 94.86 / 97 Perfect Score

`AlphaZero · sims32` achieves **`81.91`** pure network score and **`94.86 / 97`** when evaluated with 32-simulation PUCT MCTS (`84.05` best checkpoint, `67.3%` full boards) after resolving 11 search degeneration pitfalls detailed in [`docs/BUSCA_DEGENERADA.md`](docs/BUSCA_DEGENERADA.md).

### Natural Gradient Curvature in 1.6% of Gradient Updates

`ACEKTR` (`80.02`, `0.3h`) and `ACKTR` (`78.13`, best `85.84`) reach PPO-tier scores in **~610 gradient updates** versus PPO's `~38,273` updates, trading wall-clock efficiency for higher cross-seed spread (`±7.71` for `ACEKTR`, `±19.11` for `ACKTR`); `ASINGD` reaches `74.06` without matrix inversion.

### Canonical Rainbow (`n_steps=3`) Starves 100% of Episodes

With `n_steps=3` from Hessel et al., Rainbow scores **`0.57`** (worse than masked random `1.21`) because **100% of episodes stall into safe circling until starvation**. Switching to Data-Efficient Rainbow (`n_steps=20`, [arXiv:1906.05243](https://arxiv.org/abs/1906.05243)) raises score to **`65.43`**.

<a id="results"></a>
## Benchmark Results

> [!NOTE]
> Complete auto-generated scoreboard including ablations and excluded `comparable=False` runs: **[`docs/RESULTADOS.md`](docs/RESULTADOS.md)** (`python -m snakeai.arena --all`).

**Protocol:** `10×10` board · `(10, 10, 5)` egocentric `channels_last` observation · `3` relative actions with immediate-death mask · **5,000,000 env steps** · **1,000 greedy eval episodes** (`seed=123`) without flood-fill filter · Perfect score = **97**.

`Score (last)` reports the **median across seeds** of final checkpoint mean score. Arms with `<3` seeds are marked **Partial**.

| Algorithm · Variant | Seeds | Score (last) | Status |
|---|---:|---:|---|
| `soap · resnet_small` | **3** | **85.55** (±0.89 · 72.7% full) | Complete (3/3) |
| `alphazero · sims32` | **3** | **81.91** (**94.86** w/ 32 sims) | Complete (3/3) |
| `ppo · resnet_small` | **3** | **81.50** (±3.45 · 61.4% full) | Complete (3/3) |
| `acektr · resnet_small` | **3** | **80.02** (±7.71 · 0.3h) | Complete (3/3) |
| `acktr · resnet_small` | **3** | **78.13** (±19.11 · best 85.84) | Complete (3/3) |
| `acer · resnet_small` | **3** | **77.84** (±14.53 · best 85.77) | Complete (3/3) |
| `asingd · resnet_small` | **3** | **74.06** (±15.76 · 0.6h) | Complete (3/3) |
| `a2c · resnet_small` | **3** | **69.61** (±7.72 · 0.3h) | Complete (3/3) |
| `rainbow · completo` | **3** | **65.43** (±27.01 · 12.0% full) | Complete (3/3) |
| `dreamerv3 · dreamer_small` | **2**\* | **50.67**\* (`64.37` post-fix) | **Partial**\* (2 pending) |
| `muzero · unroll5` | **1** | **49.26** (best 66.05 · 6.8h) | **Partial (1/3)** |
| `dqn · base` | **3** | **47.11** (±2.86 · 1.9h) | Complete (3/3) |
| `lbc · resnet_small` | **1** | **38.82** (`46.16` w/ shaping) | **Partial (1/3)** |
| `meme · nfnet_small` | **3** | **12.84** (±0.77 · 1.1h) | Complete (3/3) |
| *Random floor (masked)* | 5 | **1.21** (±0.06) | Baseline |

> \* **DreamerV3 Nuance:** `docs/RESULTADOS.md` aggregates `2` runs under `dreamer_small` (`36.98` pre-fix `seed0` + **`64.37`** post-fix `seed0`). On the current post-fix baseline ([`docs/DREAMERV3.md`](docs/DREAMERV3.md)), `DreamerV3` has **1 post-fix seed (`64.37`)** with 2 remaining. Parameter counts, wall-clock hours, and best-checkpoint tables live in [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_tempo_dark.png" />
    <img src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_tempo_light.png" alt="Same 14 algorithms plotted against wall-clock compute hours instead of environment steps" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_melhores_dark.png" />
    <img src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/arena_melhores_light.png" alt="Comparison of Last Checkpoint, Best Checkpoint, and With Search medians across seeds" width="100%" />
  </picture>
</p>

<a id="contract"></a>
## Comparability Contract &amp; Single-Source Pipeline

Every `history.json` under `runs/` is schema-validated by [`snakeai/record.py`](snakeai/record.py) (`Schema v2`) and checked in CI. All **25 notebooks** in `notebooks/` are generated from `snakeai/` by `tools/gerar_notebooks.py` with an embedded SHA-256 package signature (`ASSINATURA_PACOTE`) so zero-install Colab and Kaggle runs stay locked to tested package code[^2]:

```mermaid
flowchart LR
    PKG["snakeai/ Core Package (Single Source)"] --> GEN["tools/gerar_notebooks.py (SHA-256)"]
    PKG --> PYTEST["tests/ (1,383 Pytest Cases)"]
    GEN --> NB["notebooks/ (25 Standalone .ipynb)"]
    NB --> RUN["Colab T4 / Kaggle / Local Training (5M Steps)"]
    RUN --> REC["runs/.../history.json (Schema v2)"]
    REC --> ARENA["python -m snakeai.arena --all -> docs/RESULTADOS.md"]
```

$$T_{\text{starve}}(L) = 100 + 2L \qquad \text{Score}_{\max} = 10 \times 10 - 3 = 97$$

<dl>
  <dt><strong>Simulator &amp; Observation Tensor</strong></dt>
  <dd><code>VecSnake</code> pure-NumPy vectorized boards emitting <code>(10, 10, 5)</code> <code>channels_last</code> egocentric frames (body, head, tail decay, food, length).</dd>
  <dt><strong>Action Space &amp; Reward</strong></dt>
  <dd><code>3</code> relative actions (left, straight, right) protected by an immediate-death mask; <code>+1</code> food, <code>-1</code> death, <code>0</code> step, plus potential shaping decaying linearly to zero at 25% of training.</dd>
  <dt><strong>Budget &amp; Evaluation</strong></dt>
  <dd>Fixed <code>5,000,000</code> environment steps per run, scored across <code>1,000</code> greedy episodes at <code>seed=123</code> without post-hoc safety overrides.</dd>
</dl>

<details>
  <summary><strong>Repository Architecture Tree</strong> — modules under <code>snakeai/</code>, <code>tools/</code> &amp; <code>runs/</code></summary>

```text
snake-arena/
├── snakeai/                  # Core package (single source of truth)
│   ├── env/                  # VecSnake + GIF renderer
│   ├── nets/                 # CNN2/3/4, ResNet, NFNet, Dreamer RSSM, heads & registry
│   ├── agents/               # 14 RL agents inheriting common base.py contract
│   ├── memory/               # Uniform replay, sum-tree PER, trajectories, sequences
│   ├── search/               # Shared MCTS + exposed dynamics (AlphaZero & MuZero)
│   ├── kfac.py               # Pure Keras 3 K-FAC, EK-FAC, and inverse-free SINGD
│   ├── bandit.py             # Non-stationary discounted UCB (LBC & MEME)
│   ├── otimizadores.py       # First-order optimizer axis (Adam, AdamW, RMSprop, Lion, SGD)
│   ├── eval.py               # Deterministic 1,000-ep evaluator & random masked floor
│   ├── record.py             # history.json v2 schema, contract validator & model cards
│   ├── plataforma.py         # Auto-detects Colab / Kaggle / local persistent storage
│   ├── arena.py              # `python -m snakeai.arena --all`
│   ├── plot.py               # Dark/light figure generation
│   └── export.py             # SavedModel -> TFLite (fp16/int8) & action parity checks
├── notebooks/                # 25 generated standalone notebooks (14 algos + 11 ablations)
├── docs/                     # Comparability contract, results, diagnostics & bibliography
├── tools/                    # Notebook generator, parameter tables, model cards, re-evaluator
├── runs/                     # Versioned history.json, curve PNGs, episode GIFs & model cards
├── legacy/                   # 15 archived legacy notebooks (13 from colab-rl + 2 retired)
├── results/legacy/           # Normalized 2019 DQN historical CSVs
└── tests/                    # 27 test modules (1,383 collected cases)
```

</details>

<a id="algorithms"></a>
## 14 Algorithms, 11 Ablations &amp; Cloud Launchers

Every notebook runs standalone on **Colab (Free T4 GPU)**, **Kaggle (`Save & Run All` headless)**, or locally with automatic checkpoint resumption.

| Algorithm / Ablation | Paper | Notebook | Cloud Launchers |
|---|:---:|---|---|
| **PPO** (`81.50` baseline) | [📎](https://arxiv.org/abs/1707.06347) | `01_ppo.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/01_ppo.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/01_ppo.ipynb) |
| **DQN** (`47.11` unified family) | [📎](https://arxiv.org/abs/1312.5602) | `02_dqn.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/02_dqn.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/02_dqn.ipynb) |
| **Rainbow** (`65.43`, `n_steps=20`) | [📎](https://arxiv.org/abs/1710.02298) | `03_rainbow.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/03_rainbow.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/03_rainbow.ipynb) |
| **A2C** (`69.61`, `t_max=5`) | [📎](https://arxiv.org/abs/1602.01783) | `04_a2c.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/04_a2c.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/04_a2c.ipynb) |
| **ACER** (`77.84`, Retrace + IS) | [📎](https://arxiv.org/abs/1611.01224) | `05_acer.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/05_acer.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/05_acer.ipynb) |
| **AlphaZero** (`81.91` net / **`94.86`** search) | [📎](https://arxiv.org/abs/1712.01815) | `06_alphazero.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/06_alphazero.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/06_alphazero.ipynb) |
| **MuZero** (`49.26`, 1/3 seeds) | [📎](https://arxiv.org/abs/1911.08265) | `07_muzero.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/07_muzero.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/07_muzero.ipynb) |
| **ACKTR** (`78.13` in 610 updates) | [📎](https://arxiv.org/abs/1708.05144) | `08_acktr.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/08_acktr.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/08_acktr.ipynb) |
| **DreamerV3** (`64.37` post-fix seed0) | [📎](https://arxiv.org/abs/2301.04104) | `09_dreamerv3.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/09_dreamerv3.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/09_dreamerv3.ipynb) |
| **LBC** (`38.82`, 1/3 seeds) | [📎](https://arxiv.org/abs/2305.05239) | `10_lbc.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/10_lbc.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/10_lbc.ipynb) |
| **SOAP** (**#1 `85.55`**, 72.7% wins) | [📎](https://arxiv.org/abs/2407.18913) | `11_soap.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/11_soap.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/11_soap.ipynb) |
| **ACEKTR** (`80.02`, EK-FAC) | [📎](https://arxiv.org/abs/1806.03884) | `12_acektr.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/12_acektr.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/12_acektr.ipynb) |
| **MEME** (`12.84`, Agent57 Appendix B) | [📎](https://arxiv.org/abs/2209.07550) | `13_meme.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/13_meme.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/13_meme.ipynb) |
| **ASINGD** (`74.06`, Lie-space SINGD) | [📎](https://arxiv.org/abs/2312.05705) | `14_asingd.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/14_asingd.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/14_asingd.ipynb) |
| ↳ **LBC — golden bullet** (`γ=0.999`) | — | `89_lbc_bala_de_ouro.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/89_lbc_bala_de_ouro.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/89_lbc_bala_de_ouro.ipynb) |
| ↳ **LBC — population &amp; shaping** (`46.16`) | — | `90_lbc_populacao.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/90_lbc_populacao.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/90_lbc_populacao.ipynb) |
| ↳ **DreamerV3 — fidelity ablations** (6 arms) | — | `91_dreamerv3_ablacoes.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/91_dreamerv3_ablacoes.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/91_dreamerv3_ablacoes.ipynb) |
| ↳ **MuZero — unroll &amp; Appendix H** (`69.73`) | — | `92_muzero_ablacoes.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/92_muzero_ablacoes.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/92_muzero_ablacoes.ipynb) |
| ↳ **AlphaZero — MCTS leave-one-out** (17 arms) | — | `93_alphazero_ablacoes.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/93_alphazero_ablacoes.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/93_alphazero_ablacoes.ipynb) |
| ↳ **Rainbow — `n_steps=3` control** (`0.57`) | — | `94_rainbow_nstep3.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/94_rainbow_nstep3.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/94_rainbow_nstep3.ipynb) |
| ↳ **A2C — sparse budget control** (`53.60`) | — | `95_a2c_orcamento_esparso.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/95_a2c_orcamento_esparso.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/95_a2c_orcamento_esparso.ipynb) |
| ↳ **PPO — sparse budget control** (`64.56`) | — | `96_ppo_orcamento_esparso.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/96_ppo_orcamento_esparso.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/96_ppo_orcamento_esparso.ipynb) |
| ↳ **PPO — 6th hunger channel** (`comparable=False`) | — | `97_ppo_canal_de_fome.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/97_ppo_canal_de_fome.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/97_ppo_canal_de_fome.ipynb) |
| ↳ **ACKTR — trust-region ablations** | — | `98_acktr_ablacoes.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/98_acktr_ablacoes.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/98_acktr_ablacoes.ipynb) |
| ↳ **Network &amp; optimizer sweep** | — | `99_ablacoes.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/voaneves/snake-arena/blob/main/notebooks/99_ablacoes.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/voaneves/snake-arena/blob/main/notebooks/99_ablacoes.ipynb) |

<details>
<summary><b>Supporting Component Papers</b> — complete verified bibliography in <code>docs/REFERENCIAS.md</code></summary>

| Component | Used In | Paper |
|---|---|---|
| GAE(λ) | PPO, A2C, ACKTR, ACEKTR, SOAP | Schulman et al., 2015 [📎](https://arxiv.org/abs/1506.02438) |
| Double Q-learning | DQN (`double`), Rainbow | van Hasselt et al., 2015 [📎](https://arxiv.org/abs/1509.06461) |
| Dueling Networks | DQN (`dueling`), Rainbow | Wang et al., 2015 [📎](https://arxiv.org/abs/1511.06581) |
| Prioritized Replay | DQN (`per`), Rainbow | Schaul et al., 2015 [📎](https://arxiv.org/abs/1511.05952) |
| C51 Distributional RL | DQN (`c51`), Rainbow | Bellemare et al., 2017 [📎](https://arxiv.org/abs/1707.06887) |
| NoisyNet | DQN (`noisy`), Rainbow | Fortunato et al., 2017 [📎](https://arxiv.org/abs/1706.10295) |
| Data-Efficient Rainbow | Rainbow (`03`) | van Hasselt et al., 2019 [📎](https://arxiv.org/abs/1906.05243) |
| Retrace(λ) | ACER (`05`) | Munos et al., 2016 [📎](https://arxiv.org/abs/1606.02647) |
| K-FAC (Dense &amp; Conv) | `snakeai/kfac.py` | Martens &amp; Grosse, 2015 [📎](https://arxiv.org/abs/1503.05671) · Grosse &amp; Martens, 2016 [📎](https://arxiv.org/abs/1602.01407) |
| Option-Critic | SOAP contrast | Bacon, Harb &amp; Precup, 2016 [📎](https://arxiv.org/abs/1609.05140) |
| V-trace / IMPALA | LBC (`10`) | Espeholt et al., 2018 [📎](https://arxiv.org/abs/1802.01561) |
| Discounted UCB Bandit | `snakeai/bandit.py` | Garivier &amp; Moulines, 2008 [📎](https://arxiv.org/abs/0805.3415) |
| Agent57 / NGU / RND | MEME (`13`), LBC (`10`) | Badia et al., 2020 [📎](https://arxiv.org/abs/2003.13350) · Badia et al., 2019 [📎](https://arxiv.org/abs/2002.06038) · Burda et al., 2018 [📎](https://arxiv.org/abs/1810.12894) |
| NFNet / Scaling / Churn | MEME (`13`) | Brock et al., 2021 [📎](https://arxiv.org/abs/2102.06171) · Schaul et al., 2021 [📎](https://arxiv.org/abs/2105.05347) · Schaul et al., 2022 [📎](https://arxiv.org/abs/2206.00730) |
| ResNet &amp; GroupNorm | Backbone networks | He et al., 2015 [📎](https://arxiv.org/abs/1512.03385) · Wu &amp; He, 2018 [📎](https://arxiv.org/abs/1803.08494) |
| Adam, AdamW &amp; Lion | `snakeai/otimizadores.py` | Kingma &amp; Ba, 2014 [📎](https://arxiv.org/abs/1412.6980) · Loshchilov &amp; Hutter, 2017 [📎](https://arxiv.org/abs/1711.05101) · Chen et al., 2023 [📎](https://arxiv.org/abs/2302.06675) |

</details>

<a id="quickstart"></a>
## Quickstart &amp; Documentation

```bash
git clone https://github.com/voaneves/snake-arena.git
cd snake-arena
pip install -r requirements.txt
pytest -q
python tools/gerar_notebooks.py --check
python -m snakeai.arena --all
```

Train any agent locally in 4 lines of Python:

```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

from snakeai.agents import PPO, PPOConfig

agent = PPO(PPOConfig(seed=0, net="resnet_small", total_steps=5_000_000))
record = agent.train()
```

<details>
  <summary><strong>Technical Reports (<code>docs/</code>)</strong> — 15 verified engineering reports</summary>

| Document | Topic |
| :--- | :--- |
| [`docs/RESULTADOS.md`](docs/RESULTADOS.md) | Complete auto-generated benchmark &amp; ablation tables |
| [`docs/COMPARABILITY.md`](docs/COMPARABILITY.md) | Comparability rules, parameter counts, and statistical protocol |
| [`docs/REFERENCIAS.md`](docs/REFERENCIAS.md) | Full paper-to-code-to-test traceability matrix |
| [`docs/BUSCA_DEGENERADA.md`](docs/BUSCA_DEGENERADA.md) | Why AlphaZero PUCT collapsed under positive values + the 11 fixes |
| [`docs/ORCAMENTO_DE_GRADIENTE.md`](docs/ORCAMENTO_DE_GRADIENTE.md) | Gradient-update budget ablation across PPO, A2C &amp; DQN |
| [`docs/CANAL_DE_FOME.md`](docs/CANAL_DE_FOME.md) | Why the 6th hunger observation channel failed |
| [`docs/SOAP.md`](docs/SOAP.md) · [`docs/EKFAC.md`](docs/EKFAC.md) · [`docs/SINGD.md`](docs/SINGD.md) | Options vs PPO, EK-FAC vs ACKTR, and inverse-free SINGD |
| [`docs/LBC.md`](docs/LBC.md) · [`docs/DREAMERV3.md`](docs/DREAMERV3.md) · [`docs/MEME.md`](docs/MEME.md) | LBC autopsies, DreamerV3 line-by-line audit, and MEME deviations |
| [`docs/PROCEDENCIA.md`](docs/PROCEDENCIA.md) · [`docs/REVISAO_ALGORITMOS.md`](docs/REVISAO_ALGORITMOS.md) | Package-hash provenance and full codebase audit |

</details>

<a id="keras3"></a>
## Keras 3 &amp; TFLite Porting Notes

> [!WARNING]
> **Silent TFLite Weight Drop in Keras 3:** `TFLiteConverter.from_concrete_functions(...)` compiles without error while silently dropping weights (producing NaN inference). Always export via `model.export(dir, format="tf_saved_model")` first ([`snakeai/export.py`](snakeai/export.py)), and verify multi-head output tensor ordering (`ACER`, `LBC`) with [`tests/test_export.py`](tests/test_export.py).

Every module targets **Keras 3 with `KERAS_BACKEND="tensorflow"`** (`>= 2.20`) using portable `keras.ops` and eliminates all TF1 / legacy Keras 2 APIs (`tf.Session`, `tensorflow.contrib.kfac`, `channels_first`, `.h5` weights).

## Related Repositories &amp; Acknowledgments

- **[`voaneves/snake-on-pygame`][pygame-repo]** — Playable Pygame Snake game with human difficulty modes, local leaderboard (`resources/scores.json`), and Gym-like API.
- **[`voaneves/colab-rl`][colab-repo]** — Legacy 2018–2023 TensorFlow/Keras notebook archive (preserved under [`legacy/`](legacy/) and [`results/legacy/`](results/legacy/)).
- **Acknowledgments:** [@farizrahman4u](https://github.com/farizrahman4u) (`qlearning4k` Snake base), [@chuyangliu](https://github.com/chuyangliu) (relative actions), [@Kaixhin](https://github.com/Kaixhin) (`CNN3` Rainbow architecture), [@Thrandis](https://github.com/Thrandis) (`EKFAC-pytorch` reference), and *The 37 Implementation Details of PPO*.

<a id="contact"></a>
## Contact

<p>
  <a href="https://voaneves.com/en/#contact"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/hire-dark.svg" /><img alt="Let's talk" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/hire-light.svg" height="40" /></picture></a>
  <a href="https://voaneves.com/en/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/site-dark.svg" /><img alt="voaneves.com" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/buttons/site-light.svg" height="40" /></picture></a>
</p>

<a href="https://linkedin.com/in/voaneves">LinkedIn</a> · <a href="mailto:victorneves478@gmail.com">E-mail</a>

<p align="center">
  <img alt="VOANEVES mark" src="https://raw.githubusercontent.com/voaneves/snake-arena/main/assets/brand/mark-duo.svg" width="32" height="32" />
</p>

<p align="center"><sub>Released under the <a href="./LICENSE">MIT License</a> © 2026 <a href="https://github.com/voaneves">Victor Neves</a> · <strong>VOANEVES.</strong></sub></p>

<p align="center"><sub><a href="#top">↑ Back to top</a></sub></p>

[^1]: Every published table row is validated by `snakeai/record.py` (`Schema v2`) and aggregated directly by `python -m snakeai.arena --all` into `docs/RESULTADOS.md`.
[^2]: Notebook generation embeds exact module hashes via `ASSINATURA_PACOTE` so Colab and Kaggle runs match `snakeai/` deterministically (`tests/test_notebooks.py`).

[pygame-repo]: https://github.com/voaneves/snake-on-pygame
[colab-repo]: https://github.com/voaneves/colab-rl
