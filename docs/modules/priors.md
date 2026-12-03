# `PriorSynthesiser` (`flowportfolio.priors`)

`PriorSynthesiser` constructs `skfolio` prior estimators from a `Universe` so
you can swap return and covariance assumptions without rewriting optimiser
boilerplate. It supports four regimes: denoised/shrunk empirical priors,
Black-Litterman equality views, Entropy Pooling inequality and ranking views,
and VineCopula synthetic stress priors.

Views are authored in annualised return terms using either ticker symbols or
group names from `universe.metadata` (for example, `"SPY == 0.08"` or
`"SPY >= AGG + 0.02"`). `PriorSynthesiser` translates those expressions into
period-scaled, `skfolio`-compatible view strings and validates every identifier
against the universe.

## Working Example

```python
from skfolio.moments import (
    EWCovariance,
    EWMu,
    LedoitWolf,
    ShrunkMu,
    ShrunkMuMethods,
)
from skfolio.prior import EmpiricalPrior

from flowportfolio import PriorSynthesiser, Universe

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

# 1. Empirical prior with Ledoit-Wolf shrinkage and Bayes-Stein expected returns
empirical_prior = PriorSynthesiser(universe).build_empirical_prior(
    covariance_estimator=LedoitWolf(),
    mu_estimator=ShrunkMu(method=ShrunkMuMethods.BAYES_STEIN),
)

# 2. Online EWMA prior (for streaming run_online_evaluation)
online_ewma_prior = EmpiricalPrior(
    mu_estimator=EWMu(half_life=40),
    covariance_estimator=EWCovariance(half_life=40),
)

# 3. Black-Litterman prior from annualised equality views
bl_prior = (
    PriorSynthesiser(universe)
    .add_market_view("SPY == 0.08", confidence=0.70)
    .build_black_litterman_prior(tau=0.05, risk_free_rate=0.03)
)

# 4. Entropy Pooling prior from inequality / ranking views
ep_prior = (
    PriorSynthesiser(universe)
    .add_market_view("SPY >= AGG + 0.02", confidence=1.0, average_groups=True)
    .build_entropy_prior()
)

# 5. VineCopula synthetic stress prior preserving tail dependencies
synthetic_prior = PriorSynthesiser(universe).build_synthetic_prior(
    n_samples=5000,
    random_state=42,
)
```

## API Reference

::: flowportfolio.priors
