"""Structural protocol abstractions for flowportfolio.

This module defines [`UniverseProtocol`][flowportfolio.core.protocols.UniverseProtocol],
a lightweight `typing.Protocol` that captures the minimal structural interface
required by constraint compilers. Any object exposing `tickers`
and `metadata` properties satisfies this protocol, allowing
lightweight mocks and alternative data containers to be used
in place of the full [`Universe`][flowportfolio.core.universe.Universe]
class without incurring its heavy third-party dependencies.

Because `isinstance` checks against a `@runtime_checkable` protocol
invoke property getters (and `Universe.returns` raises before
`fetch_data()` is called),
[`is_universe_protocol`][flowportfolio.core.protocols.is_universe_protocol]
is provided as a non-evaluating structural validator.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class UniverseProtocol(Protocol):
    """Minimal structural interface for asset universe containers.

    Any object that exposes ``tickers``, ``metadata``, ``returns``, ``fees``,
    and ``periods_per_year`` satisfies this protocol.

    This protocol is ``@runtime_checkable``, so ``isinstance`` checks
    work at runtime (structural attribute presence is verified, not
    value types).
    """

    @property
    def tickers(self) -> list[str]:
        """List of asset ticker symbols."""
        ...

    @property
    def metadata(self) -> dict[str, str]:
        """Mapping of ticker symbol to group tag string."""
        ...

    @property
    def returns(self) -> pd.DataFrame:
        """Asset returns DataFrame."""
        ...

    @property
    def fees(self) -> dict[str, float]:
        """Asset management fees mapping."""
        ...

    @property
    def periods_per_year(self) -> int:
        """Number of return observations per calendar year (e.g. 252, 52, 12, 4, 1)."""
        ...


def is_universe_protocol(obj: object) -> bool:
    """Verify structural conformance to UniverseProtocol without invoking lazy properties."""
    for attr in ("tickers", "metadata", "fees"):
        if not hasattr(obj, attr):
            return False
    # Check descriptor on class or instance dict without triggering Universe.returns ValueError
    has_returns = (
        hasattr(type(obj), "returns")
        or "returns" in getattr(obj, "__dict__", {})
        or hasattr(obj, "_returns")
    )
    has_ppy = (
        hasattr(type(obj), "periods_per_year")
        or "periods_per_year" in getattr(obj, "__dict__", {})
        or hasattr(obj, "periods_per_year")
    )
    if not (has_returns and has_ppy):
        return False
    return (
        isinstance(getattr(obj, "tickers", None), list)
        and isinstance(getattr(obj, "metadata", None), dict)
        and isinstance(getattr(obj, "fees", None), dict)
    )
