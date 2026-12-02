# `StrategyBuilder` (`flowportfolio.strategies`)

`StrategyBuilder` combines a `ConstraintSpec` and an optional `BasePrior` into
either a leak-proof `sklearn.pipeline.Pipeline` (`build_pipeline()`) or a
Nested Clusters Optimisation ensemble (`build_nco()`). It automatically injects
group constraints, management fees, transaction costs, and turnover bounds into
compatible optimisers while cloning templates defensively.

When pre-selection transformers such as `DropCorrelated` are added,
`StrategyBuilder` wraps them in a feasibility guard so dropped assets never
make linear group constraints infeasible. Fallback optimisers can be attached
via `set_optimizer(..., fallbacks=[...])` to guarantee graceful degradation if
a convex solver fails on an ill-conditioned fold.

## Working Example

```python
from skfolio.optimization import (
    HierarchicalRiskParity,
    MeanRisk,
    RiskBudgeting,
)
from skfolio.pre_selection import DropCorrelated

from flowportfolio import (
    ConstraintBuilder,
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

constraints = (
    ConstraintBuilder(universe)
    .min_group("core", 0.30)
    .max_group("satellite", 0.35)
    .build()
)
prior = PriorSynthesiser(universe).build_empirical_prior()

# Standard feasibility-guarded pipeline with fallback optimiser
pipeline = (
    StrategyBuilder(constraints=constraints, prior=prior)
    .add_pre_selection(DropCorrelated(threshold=0.90))
    .set_optimizer(MeanRisk(), fallbacks=[HierarchicalRiskParity()])
    .build_pipeline()
)

# Nested Clusters Optimisation (NCO) ensemble (no linear/turnover constraints)
fee_only_spec = ConstraintBuilder(universe).build()
nco_estimator = StrategyBuilder(constraints=fee_only_spec, prior=prior).build_nco(
    inner_estimator=MeanRisk(),
    outer_estimator=RiskBudgeting(),
    clusterer="ward",
    random_state=42,
)
```

## API Reference

::: flowportfolio.strategies
