# `Universe` (`flowportfolio.core.universe`)

`Universe` is the foundational data state manager at the start of every
`flowportfolio` pipeline. It validates ticker symbols, group metadata, and
annualised management fees (Total Expense Ratios), fetches adjusted close
prices through a pluggable data provider (defaulting to `YFinanceProvider`),
forward-fills bounded cross-exchange holiday gaps, and computes simple daily
returns via `skfolio.preprocessing.prices_to_returns`.

Calling `anchor_history()` trims leading pre-inception `NaN` rows so every
asset shares a common start date before downstream constraint compilation,
prior synthesis, and cross-validation. Any download or calendar-hygiene failure
is surfaced via `DataFetchError` or `ValueError`.

## Working Example

```python
from flowportfolio import DataFetchError, Universe

universe = Universe(
    tickers=["SPY", "QQQ", "AGG", "GLD"],
    metadata={
        "SPY": "core",
        "QQQ": "satellite",
        "AGG": "defensive",
        "GLD": "defensive",
    },
    fees={
        "SPY": 0.0009,
        "QQQ": 0.0020,
        "AGG": 0.0003,
        "GLD": 0.0040,
    },
)

try:
    universe.fetch_data(
        start="2021-01-01",
        end="2025-12-31",
        max_ffill_days=5,
    )
    universe.anchor_history()
except (DataFetchError, ValueError) as exc:
    raise RuntimeError(f"Universe initialisation failed: {exc}") from exc

returns = universe.returns
print(
    f"Anchored {len(returns)} trading days x {len(universe.tickers)} assets "
    f"({returns.index[0].date()} -> {returns.index[-1].date()}, "
    f"periods_per_year={universe.periods_per_year})"
)
```

## API Reference

::: flowportfolio.core.universe
