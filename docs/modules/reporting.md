# `Reporter` (`flowportfolio.core.reporting`)

`Reporter` consumes an `ExperimentResult` or `skfolio.Population` produced by
`PortfolioExperimentEngine` and turns out-of-sample trajectories into
decision-ready diagnostics. It extracts standardised performance tables
(`extract_metrics_dataframe()`), renders interactive Plotly figures
(`get_plotly_figures()`, `generate_tearsheet()`, `plot_stress_impact()`),
and exports Markdown summary artefacts (`to_markdown_artifact()`).

When initialised with an `ExperimentResult`, `Reporter` automatically resolves
live terminal weights alongside fold-level out-of-sample statistics so strategy
compositions reflect the actionable target allocation rather than an older fold.

## Working Example

```python
from skfolio.optimization import MeanRisk

from flowportfolio import (
    ConstraintBuilder,
    PortfolioExperimentEngine,
    PriorSynthesiser,
    Reporter,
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
emp_prior = PriorSynthesiser(universe).build_empirical_prior()
stress_prior = PriorSynthesiser(universe).build_synthetic_prior(
    n_samples=5000, random_state=42
)

engine = PortfolioExperimentEngine(universe, n_jobs=-1)
engine.add_strategy(
    "Empirical Baseline",
    StrategyBuilder(constraints=constraints, prior=emp_prior)
    .set_optimizer(MeanRisk())
    .build_pipeline(),
    grid={},
)
engine.add_strategy(
    "Stress Strategy",
    StrategyBuilder(constraints=constraints, prior=stress_prior)
    .set_optimizer(MeanRisk())
    .build_pipeline(),
    grid={},
)

result = engine.run_robustness_test(
    cv_type="walk_forward",
    train_size=252,
    test_size=63,
    return_result=True,
)

reporter = Reporter(result)
metrics_df = reporter.extract_metrics_dataframe()
md_report = reporter.to_markdown_artifact(baseline_tag="Empirical Baseline")
figures = reporter.get_plotly_figures(
    baseline_tag="Empirical Baseline",
    unroll_folds=True,
)
# figures contains: "cvar_boxplot", "drawdown_distribution", "best_composition"
print(metrics_df)
```

## API Reference

::: flowportfolio.core.reporting
