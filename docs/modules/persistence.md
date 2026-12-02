# `PersistenceManager` (`flowportfolio.persistence`)

`PersistenceManager` provides the final Git-Ops persistence stage of the
`flowportfolio` pipeline. It atomically serialises `ExperimentResult` or
`skfolio.Population` objects to NaN-sanitised JSON snapshots, enforces
directory sandboxing against path-traversal and symlink escapes, and generates
collision-resistant UTC ISO-week filenames via `export_gitops_artifact()`.

Over time, accumulated snapshots in an export directory can be reloaded with
`load_snapshot()` or aggregated into a chronological weight-trajectory table
using `calculate_trajectory_history()`.

## Working Example

```python
from pathlib import Path

from skfolio.optimization import MeanRisk

from flowportfolio import (
    ConstraintBuilder,
    PersistenceManager,
    PortfolioExperimentEngine,
    PriorSynthesiser,
    StrategyBuilder,
    Universe,
)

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
universe.fetch_data(start="2021-01-01", end="2025-12-31")
universe.anchor_history()

constraints = ConstraintBuilder(universe).min_group("core", 0.30).build()
prior = PriorSynthesiser(universe).build_empirical_prior()
pipeline = (
    StrategyBuilder(constraints=constraints, prior=prior)
    .set_optimizer(MeanRisk())
    .build_pipeline()
)

engine = PortfolioExperimentEngine(universe, n_jobs=-1)
engine.add_strategy("Selected Strategy", pipeline, grid={})
result = engine.run_robustness_test(
    cv_type="walk_forward",
    train_size=252,
    test_size=63,
    return_result=True,
)

snapshot_dir = Path("./snapshots")
pm = PersistenceManager(base_dir=snapshot_dir)

saved_path = pm.export_gitops_artifact(
    result,
    export_dir=str(snapshot_dir),
    label="quarterly_rebalance",
)
snapshot = pm.load_snapshot(saved_path)
trajectory_df = pm.calculate_trajectory_history(
    str(snapshot_dir),
    include_custom_labels=True,
)
print("Saved snapshot:", saved_path)
print("Strategies recorded:", len(snapshot["portfolios"]))
print(trajectory_df.tail())
```

## API Reference

::: flowportfolio.persistence
