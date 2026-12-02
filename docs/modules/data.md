# `DataProviderProtocol` & `YFinanceProvider` (`flowportfolio.core.data`)

`flowportfolio.core.data` decouples historical price retrieval from `Universe`.
`DataProviderProtocol` specifies the single `fetch(tickers, start, end)` method
required to supply adjusted prices, while `YFinanceProvider` provides the
default Yahoo Finance implementation with configurable exponential-backoff
retries on transient network or empty-response errors.

Passing a custom provider implementing `DataProviderProtocol` into
`Universe.fetch_data(data_provider=...)` lets you plug in internal databases,
local Parquet/CSV stores, or deterministic in-memory fixtures for testing.

## Working Example

```python
import numpy as np
import pandas as pd

from flowportfolio import Universe
from flowportfolio.core.data import DataProviderProtocol, YFinanceProvider


class SyntheticPriceProvider:
    """Offline DataProviderProtocol implementation for reproducible tests."""

    def fetch(
        self,
        tickers: list[str],
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        dates = pd.bdate_range(start or "2023-01-02", end or "2023-06-30")
        rng = np.random.default_rng(7)
        prices = 100.0 * np.exp(
            np.cumsum(rng.normal(0.0003, 0.01, size=(len(dates), len(tickers))), axis=0)
        )
        columns = pd.MultiIndex.from_product([["Close"], tickers])
        return pd.DataFrame(prices, index=dates, columns=columns)


provider = SyntheticPriceProvider()
assert isinstance(provider, DataProviderProtocol)

universe = Universe(
    tickers=["SPY", "AGG"],
    metadata={"SPY": "core", "AGG": "defensive"},
    fees={"SPY": 0.0009, "AGG": 0.0003},
)
universe.fetch_data(start="2023-01-02", end="2023-06-30", data_provider=provider)
universe.anchor_history()

# For live Yahoo Finance downloads with custom retry tuning:
live_provider = YFinanceProvider(retries=5, backoff_base=0.5)
```

## API Reference

::: flowportfolio.core.data
