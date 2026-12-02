# Modules

Every page under `docs/modules/` pairs a concise overview and a self-contained
working example directly above the `mkdocstrings` API reference for that module.

## Public Pipeline Components

| Module | Public Symbols | Summary |
|---|---|---|
| [Universe](universe.md) | `Universe`, `DataFetchError` | Downloads, validates, holiday-fills, and anchors multi-asset return histories. |
| [Constraints](constraints.md) | `ConstraintBuilder`, `ConstraintSpec` | Compiles group bounds, combined-group caps, turnover limits, fees, and transaction costs. |
| [Priors](priors.md) | `PriorSynthesiser` | Builds Empirical, Black-Litterman, Entropy Pooling, and VineCopula synthetic stress priors. |
| [Strategies](strategies.md) | `StrategyBuilder` | Assembles feasibility-guarded pre-selection pipelines, fallback chains, and NCO ensembles. |
| [Experiment](experiment.md) | `PortfolioExperimentEngine`, `ExperimentResult`, `StrategyConfig` | Runs nested batch cross-validation or online streaming evaluation with terminal live refits. |
| [Reporting](reporting.md) | `Reporter` | Generates out-of-sample metric tables, Plotly tearsheets, and Markdown report artefacts. |
| [Delta](delta.md) | `PortfolioDeltaEngine`, `evaluate_rebalance_benefit` | Quantifies group drift, execution friction, and Hold vs. Rebalance risk/return deltas. |
| [Persistence](persistence.md) | `PersistenceManager` | Exports sandboxed Git-Ops JSON snapshots and reconstructs historical allocation trajectories. |

## Supporting Core Modules

| Module | Public Symbols | Summary |
|---|---|---|
| [Optimisation](optimisation.md) | `SkfolioGridSearchCV`, `set_previous_weights_chain` | Bridges scikit-learn grid search with `skfolio` optimisation and sequential weight chaining. |
| [Protocols](protocols.md) | `UniverseProtocol`, `is_universe_protocol` | Defines the structural universe interface and non-evaluating runtime validator. |
| [Data Providers](data.md) | `DataProviderProtocol`, `YFinanceProvider` | Declares pluggable price-fetching providers and the retry-backed `yfinance` default. |
| [Validation](validation.md) | `validate_weight`, `validate_fee` | Enforces finite `[0.0, 1.0]` scalar bounds on weights and fee rates. |
