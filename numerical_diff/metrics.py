"""Tolerance checks and error metrics for numeric arrays."""

from __future__ import annotations

from fractions import Fraction
from math import inf, isfinite, ldexp, sqrt
from numbers import Integral

import numpy as np

from .values import _numeric_objects


def _needs_exact(a, b):
    exact = a.dtype.kind in "biu" and b.dtype.kind in "biu"
    for values in (a, b):
        if values.dtype.kind == "O":
            if not _numeric_objects(values):
                raise TypeError("Object arrays must contain numbers")
            exact = True
        if values.dtype.kind in "iu" and values.itemsize >= 8 and values.size:
            if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
                exact = True
    return exact


def _real(value):
    if isinstance(value, (Integral, np.bool_)):
        return int(value)
    return Fraction(*value.as_integer_ratio()) if isfinite(value) else float(value)


def _squared_errors(a, b):
    """Exact squared magnitudes avoid overflow and rounding of large integers."""
    for x, y in zip(a.flat, b.flat):
        u, v = _real(x.real), _real(y.real)
        p, q = _real(x.imag), _real(y.imag)
        # Only non-finite components remain floats after _real.
        if any(isinstance(t, float) for t in (u, v, p, q)):
            yield (0 if u == v and p == q else inf), 0
        else:
            yield (u - v)**2 + (p - q)**2, v*v + q*q


def _within_limit(delta2, ref2, atol, rtol):
    if delta2 == inf:
        return False
    # Square sqrt(delta2) <= atol + rtol * sqrt(ref2). Only square
    # the remaining inequality when its left side is positive.
    remainder = delta2 - atol**2 - rtol**2 * ref2
    return remainder <= 0 or remainder**2 <= 4 * atol**2 * rtol**2 * ref2


def _sqrt_metric(value):
    if value == inf or not value:
        return float(value)
    # Normalize before conversion, so a representable root survives even
    # when its square exceeds float64 or would underflow.
    shift = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scaled = Fraction(value) / (Fraction(2) ** (2 * shift))
    try:
        return ldexp(sqrt(scaled), shift)
    except OverflowError:
        return inf


def _floating_errors(a, b, rtol, atol, *, metrics=False):
    # Promote before subtraction and tolerance evaluation.
    dtype = np.result_type(a.dtype, b.dtype, np.float64)
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
    with np.errstate(all="ignore"):
        finite = np.isfinite(a) & np.isfinite(b)
        equal = a == b
        delta = np.abs(a - b)
        ref = np.abs(b)
        limit = atol + rtol * ref
        close = delta <= limit
        if metrics:
            relative = delta / np.maximum(ref, 1e-12)
        overflow = finite & ~(np.isfinite(delta) & np.isfinite(limit) & np.isfinite(ref))
        if np.any(overflow):
            # Scaling the operands separately can erase a one-ULP difference.
            # Use exact squared magnitudes only for the overflowing elements.
            errors = _squared_errors(a[overflow], b[overflow])
            if metrics:
                relative = np.asarray(relative)
                relative[overflow] = [_sqrt_metric(Fraction(d, max(r, Fraction(1, 10**24))))
                                      for d, r in errors]
            else:
                close = np.asarray(close)
                absolute, relative_limit = Fraction(atol), Fraction(rtol)
                close[overflow] = [_within_limit(d, r, absolute, relative_limit) for d, r in errors]
        if not metrics:
            return equal | (finite & close)
        return (np.where(equal, 0., np.where(finite, delta, inf)),
                np.where(equal, 0., np.where(finite, relative, inf)))


def values_close(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if not rtol and not atol and a.dtype == b.dtype and a.dtype.kind in "biufc":
        return bool(np.array_equal(a, b))
    if _needs_exact(a, b):
        absolute, relative = Fraction(atol), Fraction(rtol)
        return all(_within_limit(d, r, absolute, relative) for d, r in _squared_errors(a, b))
    if a.dtype.kind not in "biufc" or b.dtype.kind not in "biufc":
        return False
    return bool(np.all(_floating_errors(a, b, rtol, atol)))


def _array_error(left: np.ndarray, right: np.ndarray, detail=None) -> tuple[float, float]:
    if left.shape != right.shape:
        return inf, inf
    if not left.size:
        return 0.0, 0.0
    if _needs_exact(left, right):
        absolute2 = relative2 = index = 0
        for i, (delta2, ref2) in enumerate(_squared_errors(left, right)):
            if delta2 > absolute2:
                absolute2, index = delta2, i
            if delta2 == inf:
                relative2 = inf
                break
            relative2 = max(relative2, Fraction(delta2, max(ref2, Fraction(1, 10**24))))
        absolute, relative = _sqrt_metric(absolute2), _sqrt_metric(relative2)
    elif left.dtype.kind in "biufc" and right.dtype.kind in "biufc":
        delta, rel = _floating_errors(left, right, 0., 0., metrics=True)
        absolute, relative = float(np.max(delta)), float(np.max(rel))
        if detail is not None:
            index = int(np.argmax(delta))
    else:
        return inf, inf
    if detail is not None and absolute > 0:
        detail.update(index=list(map(int, np.unravel_index(index, left.shape))),
                      left=str(left.flat[index]), right=str(right.flat[index]))
    return absolute, relative
