# `ConstraintBuilder` (`flowportfolio.core.constraints`)

`ConstraintBuilder` sits immediately downstream of `Universe` and compiles
investment mandates into an immutable `ConstraintSpec` object. Rather than
hand-writing `skfolio` linear constraint strings and manually scaling annual
management fees or transaction costs, you chain fluent calls for group bounds,
combined-group caps, per-asset turnover limits, and proportional trading costs.

`ConstraintSpec` automatically wires period-scaled management fees from
`universe.fees` and preserves `holding_period` metadata. When `holding_period`
is omitted (`None`), proportional transaction costs remain unamortised so
`PortfolioExperimentEngine` can reconcile them automatically against each outer
cross-validation fold's `test_size`.

## Working Example

```python
from flowportfolio import ConstraintBuilder, Universe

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

equal_weights = {t: 1.0 / len(universe.tickers) for t in universe.tickers}

constraint_spec = (
    ConstraintBuilder(universe, holding_period=63)
    .min_group("core", 0.30)
    .max_group("satellite", 0.35)
    .max_group("defensive", 0.50)
    .max_combined_groups(["satellite", "defensive"], 0.70)
    .max_turnover(0.25, equal_weights)
    .transaction_costs(10.0 / 10_000.0)  # 10 bps
    .build()
)

print("Linear constraints:", constraint_spec.linear_constraints)
print("Max per-asset turnover:", constraint_spec.max_turnover)
print("Period-scaled fees:", constraint_spec.management_fees)
```

## API Reference

::: flowportfolio.core.constraints
