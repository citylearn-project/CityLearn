# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Scalar helpers for per-step hot paths."""

import math
from typing import Any, Optional

import numpy as np


_NP_FLOATING = np.floating
_NP_NDARRAY = np.ndarray
_NP_FLOAT32 = np.float32
_NP_FLOAT64 = np.float64


def as_float(value: Any) -> Any:
    """Return a Python float for a NumPy floating scalar or 0-d array; anything else unchanged.

    NumPy 1 evaluated ``float32_scalar <op> python_float`` in float64; NumPy 2 (NEP 50) keeps it in
    float32. Reading float32 storage through this helper keeps such arithmetic in float64 under both,
    so results do not depend on the installed NumPy version.
    """

    value_type = type(value)
    if value_type is float or value_type is int:
        return value
    if value_type is _NP_FLOAT32 or value_type is _NP_FLOAT64:
        return float(value)
    if isinstance(value, _NP_FLOATING) or (
        isinstance(value, _NP_NDARRAY) and value.ndim == 0 and value.dtype.kind == 'f'
    ):
        return float(value)

    return value


def numpy1_scalar(value: Any) -> Any:
    """Return a Python int or float as ``np.float64``; anything else unchanged.

    NumPy 1 promoted ``float32_scalar <op> python_number`` to float64, but kept arithmetic between
    two float32 scalars in float32. NumPy 2 (NEP 50) treats the Python number as weak and stays in
    float32. Wrapping only the Python operand reproduces NumPy 1 under both versions without
    changing arithmetic between two NumPy scalars.
    """

    if type(value) in (float, int):
        return np.float64(value)

    return value


def clip_scalar(value: float, low: Optional[float] = None, high: Optional[float] = None) -> float:
    """Return ``float(np.clip(value, low, high))`` for a single value without NumPy call overhead.

    Follows NumPy's ``min(max(x, low), high)`` order, so NaN propagates and ``-0.0`` clipped at
    ``low=0.0`` becomes ``0.0`` exactly as ``np.clip`` does.
    """

    x = float(value)

    if low is not None and not (x > low or x != x):
        x = float(low)

    if high is not None and not (x < high or x != x):
        x = float(high)

    return x


def clip_action(value: Any, low: float, high: float) -> Any:
    """Return an action clipped to its action-space bounds ``[low, high]``.

    This is the one rule for actions outside ``action_space``, shared by the flat interface, flat
    vectors sent to an entity environment and entity table or map payloads. A finite value outside
    the bounds becomes the nearest bound, as a Python float. A value inside the bounds is returned
    as given, the same object, so in-range actions reach the devices bit for bit as sent. NaN, inf
    and non-numeric values are returned as given, so that the finiteness check rejects them rather
    than a bound hiding them.
    """

    try:
        x = float(value)
    except (TypeError, ValueError):
        return value

    if not math.isfinite(x):
        return value

    low, high = float(low), float(high)

    if x < low:
        return low

    if x > high:
        return high

    return value
