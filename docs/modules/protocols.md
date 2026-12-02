# `UniverseProtocol` (`flowportfolio.core.protocols`)

`flowportfolio.core.protocols` defines `UniverseProtocol`, the lightweight
structural interface expected by `ConstraintBuilder`, `PriorSynthesiser`,
`PortfolioExperimentEngine`, and `PortfolioDeltaEngine`. Any custom object
exposing `tickers`, `metadata`, `returns`, `fees`, and `periods_per_year`
satisfies the protocol without inheriting from `Universe` or importing
`yfinance`.

Because calling `isinstance()` on a `@runtime_checkable` protocol invokes
property getters — and `Universe.returns` raises `ValueError` before
`fetch_data()` runs — `is_universe_protocol()` is provided as a non-evaluating
structural validator.

## Working Example

```python
from dataclasses import dataclass

import pandas as pd

from flowportfolio.core.protocols import UniverseProtocol, is_universe_protocol


@dataclass
class InMemoryUniverse:
    tickers: list[str]
    metadata: dict[str, str]
    returns: pd.DataFrame
    fees: dict[str, float]
    periods_per_year: int = 252


mock_universe = InMemoryUniverse(
    tickers=["SPY", "AGG"],
    metadata={"SPY": "core", "AGG": "defensive"},
    returns=pd.DataFrame({"SPY": [0.001, -0.002], "AGG": [0.0005, 0.0002]}),
    fees={"SPY": 0.0009, "AGG": 0.0003},
)

assert is_universe_protocol(mock_universe)
assert isinstance(mock_universe, UniverseProtocol)
```

## API Reference

::: flowportfolio.core.protocols
