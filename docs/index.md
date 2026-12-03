![flowportfolio](assets/logo-light.svg#only-light){ width="480" }
![flowportfolio](assets/logo-dark.svg#only-dark){ width="480" }

*A fluent portfolio experimentation API built on top of [skfolio](https://skfolio.org/).*

`flowportfolio` abstracts away the boilerplate of `skfolio` — ticker validation,
data alignment, constraint generation, prior synthesis, pipeline assembly,
cross-validation benchmarking, tearsheet reporting, Git-Ops persistence, and
physical portfolio rebalancing — into a concise, chainable API designed for
rapid strategy research with real-world universes such as ETFs.

## Installation

Using [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv add flowportfolio
```

Using `pip`:

```bash
pip install flowportfolio
```

To build and preview the documentation locally:

```bash
uv pip install -e ".[docs]"
uv run mkdocs serve
```

## Architecture

```mermaid
flowchart LR
    A["Universe<br/>(data & alignment)"]
    --> B["ConstraintBuilder<br/>(linear constraints)"]
    --> C["PriorSynthesiser<br/>(empirical / views / synthetic)"]
    --> D["StrategyBuilder<br/>(pipeline & NCO assembly)"]
    --> E["PortfolioExperimentEngine<br/>(CV harness)"]
    --> F["Reporter<br/>(tearsheet & stress plots)"]
    --> G["PortfolioDeltaEngine<br/>(rebalance & friction analysis)"]
    --> H["PersistenceManager<br/>(Git-Ops snapshots & trajectory)"]
```

## End-to-End Quickstart

The example below walks through all eight stages of the `flowportfolio`
pipeline — from defining an ETF universe to exporting a Git-Ops snapshot and
evaluating rebalance friction:

```python
from skfolio.measures import RiskMeasure
from skfolio.optimization import HierarchicalRiskParity, MeanRisk

from flowportfolio import (
    ConstraintBuilder,
    PersistenceManager,
    PortfolioDeltaEngine,
    PortfolioExperimentEngine,
    PriorSynthesiser,
    Reporter,
    StrategyBuilder,
    Universe,
)

# 1. Define, fetch, and anchor the ETF universe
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
universe.fetch_data(start="2021-01-01", end="2025-12-31", max_ffill_days=5)
universe.anchor_history()

# 2. Compile group constraints, management fees, and transaction costs
constraints = (
    ConstraintBuilder(universe)
    .min_group("core", 0.30)
    .max_group("satellite", 0.35)
    .max_group("defensive", 0.50)
    .max_combined_groups(["satellite", "defensive"], 0.70)
    .transaction_costs(0.0010)
    .build()
)

# 3. Synthesise a denoised empirical prior
prior = PriorSynthesiser(universe).build_empirical_prior()

# 4. Assemble a leak-proof strategy pipeline with a fallback optimiser
pipeline = (
    StrategyBuilder(constraints=constraints, prior=prior)
    .set_optimizer(MeanRisk(), fallbacks=[HierarchicalRiskParity()])
    .build_pipeline()
)

# 5. Run walk-forward nested CV and compute live terminal weights
engine = PortfolioExperimentEngine(universe, n_jobs=-1)
engine.add_strategy(
    name="CoreSatellite",
    estimator=pipeline,
    grid={
        "optimizer__risk_measure": [
            RiskMeasure.VARIANCE,
            RiskMeasure.SEMI_VARIANCE,
            RiskMeasure.CVAR,
        ]
    },
)
result = engine.run_robustness_test(
    cv_type="walk_forward",
    train_size=252,
    test_size=63,
    return_result=True,
)

# 6. Inspect out-of-sample metrics and interactive tearsheet
reporter = Reporter(result)
metrics_df = reporter.extract_metrics_dataframe()
figures = reporter.get_plotly_figures(baseline_tag="CoreSatellite")

# 7. Quantify rebalance drift, friction, and Hold vs. Rebalance delta
current_holdings = {"SPY": 0.50, "QQQ": 0.20, "AGG": 0.20, "GLD": 0.10}
delta_engine = PortfolioDeltaEngine(
    universe=universe,
    current_weights=current_holdings,
    target_weights=result.live_weights["CoreSatellite"],
)
drift_df = delta_engine.calculate_group_drift()
friction_df = delta_engine.calculate_net_friction(
    portfolio_value=100_000.0,
    brokerage_bps=10.0,
    slippage_bps=5.0,
    brokerage_flat=9.95,
)

# 8. Export a sandboxed Git-Ops JSON snapshot
pm = PersistenceManager(base_dir="./snapshots")
snapshot_path = pm.export_gitops_artifact(result, export_dir="./snapshots")
```

## Explore the Modules

Visit the [Modules](modules/index.md) directory for combined guides, working
examples, and API references covering every public component and core utility.
