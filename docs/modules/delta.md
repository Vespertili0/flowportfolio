# `PortfolioDeltaEngine` (`flowportfolio.delta`)

`PortfolioDeltaEngine` bridges the gap between an optimised target allocation
from `PortfolioExperimentEngine` and your current physical portfolio holdings.
It quantifies group-level allocation drift (`calculate_group_drift()`),
execution friction vs. annualised TER savings (`calculate_net_friction()`), and
friction-adjusted Hold vs. Rebalance risk/return trade-offs
(`calculate_rebalance_delta()`).

The module also exposes the standalone helper `evaluate_rebalance_benefit()`
for direct scenario comparisons when you want to evaluate transition drag
outside the full engine class.

## Working Example

```python
import pandas as pd
from skfolio.optimization import MeanRisk

from flowportfolio import (
    ConstraintBuilder,
    PortfolioDeltaEngine,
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

current_holdings = {"SPY": 0.50, "QQQ": 0.20, "AGG": 0.20, "GLD": 0.10}
target_weights = result.live_weights["Selected Strategy"]

delta_engine = PortfolioDeltaEngine(
    universe=universe,
    current_weights=current_holdings,
    target_weights=target_weights,
)

drift_df = delta_engine.calculate_group_drift()
friction_df = delta_engine.calculate_net_friction(
    brokerage_bps=10.0,
    slippage_bps=5.0,
    portfolio_value=100_000.0,
    brokerage_flat=9.95,
)
rebalance_delta = delta_engine.calculate_rebalance_delta(
    population=result.population,
    strategy_tag="Selected Strategy",
    brokerage_bps=10.0,
    slippage_bps=5.0,
    portfolio_value=100_000.0,
    brokerage_flat=9.95,
)

print(drift_df)
print(friction_df)
print(pd.DataFrame(rebalance_delta).T)
```

## API Reference

::: flowportfolio.delta
