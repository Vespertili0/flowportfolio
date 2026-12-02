# `PortfolioExperimentEngine` (`flowportfolio.core.experiment`)

`PortfolioExperimentEngine` is the cross-validation and hyperparameter-tuning
harness at the core of `flowportfolio`. You register one or more candidate
strategies (with optional parameter grids) via `add_strategy()`, then evaluate
them out-of-sample using either batch nested cross-validation
(`run_robustness_test()` supporting `walk_forward`, `combinatorial`, and
`randomised` splitters) or streaming online evaluation
(`run_online_evaluation()`).

Passing `return_result=True` returns an immutable `ExperimentResult` that pairs
the out-of-sample `skfolio.Population` with `live_weights` fitted on the
trailing window up to the final available observation. Passing this result
directly to `Reporter` and `PersistenceManager` keeps live terminal weights
intact across downstream analysis.

## Working Example

```python
from skfolio.measures import RiskMeasure
from skfolio.model_selection import WalkForward
from skfolio.optimization import HierarchicalRiskParity, MeanRisk

from flowportfolio import (
    ConstraintBuilder,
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

baseline_pipe = (
    StrategyBuilder(constraints=constraints, prior=prior)
    .set_optimizer(MeanRisk())
    .build_pipeline()
)
candidate_pipe = (
    StrategyBuilder(constraints=constraints, prior=prior)
    .set_optimizer(MeanRisk(), fallbacks=[HierarchicalRiskParity()])
    .build_pipeline()
)

engine = PortfolioExperimentEngine(universe, n_jobs=-1)
engine.add_strategy("Empirical Baseline", baseline_pipe, grid={})
engine.add_strategy(
    "Selected Strategy",
    candidate_pipe,
    grid={
        "optimizer__risk_measure": [
            RiskMeasure.VARIANCE,
            RiskMeasure.SEMI_VARIANCE,
            RiskMeasure.CVAR,
        ]
    },
)

# Walk-forward nested CV returning an immutable ExperimentResult
wf_result = engine.run_robustness_test(
    cv_type="walk_forward",
    train_size=252,
    test_size=63,
    purged_size=0,
    return_result=True,
)
print("Live terminal weights:", wf_result.live_weights)

# Alternative splitters: CombinatorialPurgedCV and MultipleRandomizedCV
cpcv_result = engine.run_robustness_test(
    cv_type="combinatorial",
    n_folds=6,
    n_test_folds=2,
    purged_size=5,
    embargo_size=5,
    return_result=True,
)
mrcv_result = engine.run_robustness_test(
    cv_type="randomised",
    walk_forward=WalkForward(train_size=252, test_size=63),
    n_subsamples=5,
    asset_subset_size=3,
    random_state=42,
    return_result=True,
)
```

## API Reference

::: flowportfolio.core.experiment
