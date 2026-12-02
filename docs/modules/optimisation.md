# `SkfolioGridSearchCV` (`flowportfolio.core.optimisation`)

`flowportfolio.core.optimisation` provides internal optimisation plumbing used
by `PortfolioExperimentEngine` during nested cross-validation.
`SkfolioGridSearchCV` subclasses both `skfolio.optimization.BaseOptimization`
and `sklearn.model_selection.GridSearchCV` so hyperparameter search estimators
expose `weights_`, `predict()`, and `needs_previous_weights` natively to
`skfolio`'s `cross_val_predict()`.

It also isolates inner cross-validation folds from future outer-fold
`previous_weights`, supports Fold-0 entry neutralisation via
`refit_param_overrides`, and sanitises degenerate zero-risk ratio scores.
`set_previous_weights_chain()` propagates sequential weights cleanly through
pipelines and fallback chains.

## Working Example

```python
import numpy as np
import pandas as pd
from skfolio.measures import RiskMeasure
from skfolio.model_selection import WalkForward
from skfolio.optimization import MeanRisk

from flowportfolio.core.optimisation import (
    SkfolioGridSearchCV,
    set_previous_weights_chain,
)

rng = np.random.default_rng(42)
dates = pd.bdate_range("2023-01-02", periods=180)
returns = pd.DataFrame(
    rng.normal(0.0004, 0.01, size=(len(dates), 4)),
    index=dates,
    columns=["SPY", "QQQ", "AGG", "GLD"],
)

search = SkfolioGridSearchCV(
    estimator=MeanRisk(),
    param_grid={"risk_measure": [RiskMeasure.VARIANCE, RiskMeasure.SEMI_VARIANCE]},
    cv=WalkForward(train_size=60, test_size=20),
    n_jobs=1,
)
set_previous_weights_chain(
    search.estimator, {"SPY": 0.25, "QQQ": 0.25, "AGG": 0.25, "GLD": 0.25}
)
search.fit(returns)

portfolio = search.predict(returns.tail(20))
print("Best params:", search.best_params_)
print("Fitted weights:", dict(zip(returns.columns, search.weights_, strict=True)))
print("OOS Sharpe:", portfolio.sharpe_ratio)
```

## API Reference

::: flowportfolio.core.optimisation
