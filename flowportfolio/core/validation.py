"""Scalar validation helpers for portfolio weights and fee rates."""

import math


def validate_weight(weight: float) -> None:
    """Validate that a portfolio weight is a finite number in ``[0.0, 1.0]``.

    Parameters
    ----------
    weight : float
        Candidate portfolio weight or weight bound.

    Raises
    ------
    TypeError
        If ``weight`` is a ``bool`` or not numeric.
    ValueError
        If ``weight`` is non-finite or outside ``[0.0, 1.0]``.
    """
    if not isinstance(weight, (int, float)) or isinstance(weight, bool):
        raise TypeError("Weight must be numeric.")
    if not math.isfinite(weight) or not (0.0 <= weight <= 1.0):
        raise ValueError(f"Weight must be between 0.0 and 1.0, got {weight}")


def validate_fee(fee: float) -> None:
    """Validate that a fee or cost rate is a finite number in ``[0.0, 1.0]``.

    Parameters
    ----------
    fee : float
        Candidate annualised fee (TER) or transaction cost rate.

    Raises
    ------
    TypeError
        If ``fee`` is a ``bool`` or not numeric.
    ValueError
        If ``fee`` is non-finite or outside ``[0.0, 1.0]``.
    """
    if not isinstance(fee, (int, float)) or isinstance(fee, bool):
        raise TypeError("Fee must be numeric.")
    if not math.isfinite(fee) or not (0.0 <= fee <= 1.0):
        raise ValueError(f"Fee must be between 0.0 and 1.0, got {fee}")
