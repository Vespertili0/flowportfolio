# `Validation Helpers` (`flowportfolio.core.validation`)

`flowportfolio.core.validation` centralises defensive scalar validation shared
across `Universe`, `ConstraintBuilder`, and `PortfolioDeltaEngine`. Both
`validate_weight()` and `validate_fee()` reject booleans, non-numeric types,
non-finite values (`NaN`, `inf`), and values outside the closed `[0.0, 1.0]`
interval with consistent `TypeError` and `ValueError` exceptions.

## Working Example

```python
from flowportfolio.core.validation import validate_fee, validate_weight

validate_weight(0.35)
validate_fee(0.0009)

for invalid_weight in (-0.1, 1.2, float("nan")):
    try:
        validate_weight(invalid_weight)
    except ValueError as exc:
        print(f"Rejected weight {invalid_weight}: {exc}")

try:
    validate_fee(True)
except TypeError as exc:
    print(f"Rejected boolean fee: {exc}")
```

## API Reference

::: flowportfolio.core.validation
