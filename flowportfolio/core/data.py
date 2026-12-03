"""Market data provider protocol and default yfinance implementation."""

import math
import time
from typing import Protocol, runtime_checkable

import pandas as pd
import yfinance as yf

_TRANSIENT_DOWNLOAD_ERRORS = (ConnectionError, TimeoutError, OSError)


class _TransientEmptyDownloadError(ValueError):
    """Internal marker for transient empty or all-NaN yfinance responses."""


@runtime_checkable
class DataProviderProtocol(Protocol):
    """Structural protocol for historical price data providers.

    Any object implementing a [`fetch`][flowportfolio.core.data.DataProviderProtocol.fetch]
    method with this signature can be injected into
    [`Universe`][flowportfolio.core.universe.Universe] to supply historical
    adjusted prices without depending on `yfinance`.
    """

    def fetch(
        self, tickers: list[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """Download historical price data for the requested tickers.

        Parameters
        ----------
        tickers : list[str]
            List of asset ticker symbols to fetch.
        start : str | None, optional
            Inclusive start date string (e.g. ``"2021-01-01"``).
        end : str | None, optional
            Exclusive end date string (e.g. ``"2025-12-31"``).

        Returns
        -------
        pd.DataFrame
            Price DataFrame indexed by timestamp: a ``MultiIndex`` with
            ``"Close"`` at level 0 for multi-ticker requests, or a
            single-level ``"Close"`` / ticker-named column for a single ticker.
        """
        ...


class YFinanceProvider:
    """Default [`DataProviderProtocol`][flowportfolio.core.data.DataProviderProtocol] backed by `yfinance`.

    Wraps `yfinance.download` with exponential-backoff retries on transient
    network errors and empty/all-NaN responses.

    Parameters
    ----------
    retries : int, default=3
        Maximum number of download attempts (must be >= 1).
    backoff_base : float, default=1.0
        Base sleep duration in seconds for exponential backoff
        (``backoff_base * 2**attempt``). Set to ``0.0`` to disable sleeping.

    Raises
    ------
    ValueError
        If ``retries < 1`` or ``backoff_base`` is negative or non-finite.
    """

    def __init__(self, retries: int = 3, backoff_base: float = 1.0) -> None:
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
            raise ValueError("retries must be an integer >= 1.")
        if (
            isinstance(backoff_base, bool)
            or not isinstance(backoff_base, (int, float))
            or not math.isfinite(backoff_base)
            or backoff_base < 0.0
        ):
            raise ValueError("backoff_base must be a non-negative finite number.")
        self._retries = retries
        self._backoff_base = float(backoff_base)

    def fetch(
        self, tickers: list[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """Fetch auto-adjusted historical prices from Yahoo Finance.

        Parameters
        ----------
        tickers : list[str]
            List of asset ticker symbols to download.
        start : str | None, optional
            Inclusive start date string (ISO ``YYYY-MM-DD``).
        end : str | None, optional
            Exclusive end date string (ISO ``YYYY-MM-DD``).

        Returns
        -------
        pd.DataFrame
            Raw price DataFrame returned by `yfinance.download`.

        Raises
        ------
        ValueError
            If all retry attempts return an empty or all-NaN price slice.
        OSError
            If transient connection or timeout errors persist across retries.
        """
        data: pd.DataFrame | None = None
        for attempt in range(self._retries):
            try:
                candidate = yf.download(
                    tickers=tickers,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                )
                if candidate is None or candidate.empty:
                    raise _TransientEmptyDownloadError(
                        "yfinance returned an empty DataFrame."
                    )

                # Validate the price slice only, so missing Volume/Open/High/Low data
                # (e.g. for indices) does not abort an otherwise valid download.
                if (
                    isinstance(candidate.columns, pd.MultiIndex)
                    and "Close" in candidate.columns.get_level_values(0)
                ):
                    target_slice = candidate["Close"]
                elif "Close" in candidate.columns:
                    target_slice = candidate[["Close"]]
                else:
                    target_slice = candidate
                if target_slice.isna().all().any():
                    raise _TransientEmptyDownloadError(
                        "yfinance returned all-NaN columns for one or more tickers."
                    )
                data = candidate
                break
            except (*_TRANSIENT_DOWNLOAD_ERRORS, _TransientEmptyDownloadError):
                if attempt == self._retries - 1:
                    raise
                if self._backoff_base > 0.0:
                    time.sleep(self._backoff_base * (2**attempt))

        assert data is not None  # pragma: no cover
        return data
