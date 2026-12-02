<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="flowportfolio — Constrain. Optimise. Rebalance." src="assets/logo.png" width="540">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/pre-commit/pre-commit"><img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white" alt="pre-commit"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/Vespertili0/flowportfolio/releases"><img src="https://img.shields.io/github/v/release/Vespertili0/flowportfolio?color=orange" alt="Latest Release"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python Version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-green" alt="Licence"></a>
  <a href="https://github.com/Vespertili0/flowportfolio/actions/workflows/pr-review.yml"><img src="https://github.com/Vespertili0/flowportfolio/actions/workflows/pr-review.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://codecov.io/gh/Vespertili0/flowportfolio"><img src="https://codecov.io/gh/Vespertili0/flowportfolio/branch/main/graph/badge.svg" alt="Codecov"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"></a>
  <a href="https://skfolio.org/"><img src="https://img.shields.io/badge/skfolio-0D9488?style=flat" alt="skfolio"></a>
  <a href="https://www.prefect.io/"><img src="https://img.shields.io/badge/Prefect-070E10?style=flat&logo=prefect&logoColor=white" alt="Prefect"></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white" alt="Docker"></a>
</p>

<p align="center">
  <em>A fluent portfolio experimentation API built on top of <a href="https://skfolio.org/">skfolio</a>.</em>
</p>

`flowportfolio` abstracts away the boilerplate of `skfolio` (ticker validation, data alignment, constraint generation, hyperparameter tuning, tearsheet reporting, and physical portfolio rebalancing) into a concise, chainable API designed for rapid strategy research with real-world universes, such as ETFs.

---

## Features

| Component | Description |
|---|---|
| `Universe` | Downloads, validates, and aligns multi-asset return histories via `yfinance` |
| `ConstraintBuilder` | Fluent builder for group-level and turnover linear constraints |
| `PriorSynthesiser` | Denoised empirical priors, entropy-pooled market views, and VineCopula synthetic priors |
| `StrategyBuilder` | Assembles leak-proof `sklearn` pipelines and NCO ensembles |
| `PortfolioExperimentEngine` | Walk-forward, combinatorial, and randomised cross-validation harness |
| `Reporter` | Standardised three-panel tearsheet and stress-impact visualisation |
| `PortfolioDeltaEngine` | Quantifies trade-offs of rebalancing current holdings vs. target allocation, factoring in group drift and transaction friction |

---

## Installation

Using [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv add flowportfolio
```

Using pip:

```bash
pip install flowportfolio
```

---

## Quickstart

```python
from flowportfolio import (
    Universe,
    ConstraintBuilder,
    PortfolioExperimentEngine,
    Reporter,
)
from skfolio.optimization import MeanRisk
from skfolio.measures import RiskMeasure

# 1. Define and anchor the universe
universe = Universe(
    tickers=["SPY", "QQQ", "AGG", "GLD"],
    metadata={
        "SPY": "core",
        "QQQ": "satellite",
        "AGG": "defensive",
        "GLD": "defensive",
    },
    fees={"SPY": 0.0009, "QQQ": 0.0020, "AGG": 0.0003, "GLD": 0.0040},
)
universe.fetch_data(start="2022-01-01")
universe.anchor_history()

# 2. Build group constraints
constraints = (
    ConstraintBuilder(universe)
    .min_group("core", 0.40)
    .max_group("satellite", 0.30)
    .build()
)

# 3. Assemble the estimator with constraints via StrategyBuilder
from flowportfolio import StrategyBuilder

pipeline = (
    StrategyBuilder(constraints=constraints)
    .set_optimizer(MeanRisk(risk_free_rate=0.03 / 252))
    .build_pipeline()
)

# 4. Register strategies and run a walk-forward cross-validation
engine = PortfolioExperimentEngine(universe, n_jobs=-1)
engine.add_strategy(
    name="CoreSatellite",
    estimator=pipeline,
    grid={"optimizer__risk_measure": [RiskMeasure.VARIANCE, RiskMeasure.SEMI_VARIANCE]},
)
population = engine.run_robustness_test(
    cv_type="walk_forward", train_size=252, test_size=63
)

# 5. Generate visual tearsheet
Reporter(population).generate_tearsheet(baseline_tag="CoreSatellite")
```

---

## Modular Capabilities

### 1. Market Views & Synthetic Stress-Testing

Inject forward-looking market views into Entropy Pooling priors or generate tail-preserving synthetic return paths via VineCopula models:

```python
from flowportfolio import PriorSynthesiser

synthesiser = PriorSynthesiser(universe)

# Entropy Pooling prior from market views
entropy_prior = synthesiser.add_market_view(
    "SPY > 0.05", confidence=0.8
).build_entropy_prior()

# Synthetic prior for stress-testing tail risk
synthetic_prior = synthesiser.build_synthetic_prior(n_samples=5000)
```

### 2. Strategy Assembly & Pipeline Construction

Build leak-proof `sklearn` pipelines with pre-selection filters and fallback optimisers:

```python
from flowportfolio import StrategyBuilder
from skfolio.pre_selection import DropCorrelated
from skfolio.optimization import MeanRisk, HierarchicalRiskParity

builder = StrategyBuilder(constraints=constraints)

pipeline = (
    builder.add_pre_selection(DropCorrelated(threshold=0.85))
    .set_optimizer(
        optimizer=MeanRisk(),
        fallbacks=[HierarchicalRiskParity()],
    )
    .build_pipeline()
)
```

### 3. Rebalance & Friction Analysis

Evaluate physical portfolio allocations against target allocations to quantify group drift, risk/return deltas, and transaction friction:

```python
from flowportfolio import PortfolioDeltaEngine

current_holdings = {"SPY": 0.50, "QQQ": 0.20, "AGG": 0.20, "GLD": 0.10}
target_allocation = {"SPY": 0.40, "QQQ": 0.15, "AGG": 0.30, "GLD": 0.15}

delta_engine = PortfolioDeltaEngine(
    universe=universe,
    current_weights=current_holdings,
    target_weights=target_allocation,
)

# Group-level allocation drift
drift_df = delta_engine.calculate_group_drift()

# Risk/return comparison of holding vs rebalancing
delta_summary = delta_engine.calculate_rebalance_delta(population)

# Friction-adjusted net benefit analysis
friction = delta_engine.calculate_net_friction(
    portfolio_value=100000.0,
    brokerage_flat=9.95,
    brokerage_bps=10.0,
    slippage_bps=5.0,
)
```

---

## Architecture

```mermaid
---
config:
  layout: elk
  look: handDrawn
---
flowchart LR
    A["Universe\n(data & alignment)"]
    --> B["ConstraintBuilder\n(linear constraints)"]
    --> C["PriorSynthesiser\n(empirical / views / synthetic)"]
    --> D["StrategyBuilder\n(pipeline & NCO assembly)"]
    --> E["PortfolioExperimentEngine\n(CV harness)"]
    --> F["Reporter\n(tearsheet & stress plots)"]
    --> G["PortfolioDeltaEngine\n(rebalance & friction analysis)"]
```

---

## Development Setup

```bash
# 1. Clone the repository
git clone https://github.com/Vespertili0/flowportfolio.git
cd flowportfolio

# 2. Install dependencies (including dev extras)
uv sync

# 3. Install pre-commit hooks (ruff linting + formatting)
pre-commit install

# 4. Run pre-commit checks across all files
pre-commit run --all-files

# 5. Run the test suite
pytest
```

---

## Licence

This project is licenced under the MIT Licence.
