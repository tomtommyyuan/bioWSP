"""Decimal text -> float64 exactly as pandas' default CSV parser computes it on x86-64.

pandas' C parser (float_precision "high", the default) accumulates up to 17 digits in double precision and then
scales by a power of ten. Compiled for arm64 (e.g. Apple silicon), the same code gives a different last bit for some
numbers with 16-17 significant digits. The splits were built on x86-64, so columns whose floats are stored in a
split are parsed here in plain Python (one rounding per operation), which gives the x86-64 values on any platform.
"""
from __future__ import annotations

import numpy as np

_POW10 = [float(f"1e{k}") for k in range(309)]


def precise_float(s: str) -> float:
    """pandas' `precise_xstrtod` (decimal '.', exponent 'e'/'E', no thousands separator)."""
    p, n = 0, len(s)
    while p < n and s[p] in " \t\n\r\f\v":
        p += 1
    negative = False
    if p < n and s[p] in "+-":
        negative = s[p] == "-"
        p += 1
    number, exponent, digits, decimals = 0.0, 0, 0, 0
    while p < n and "0" <= s[p] <= "9":
        if digits < 17:
            number = number * 10.0 + (ord(s[p]) - 48)
            digits += 1
        else:
            exponent += 1
        p += 1
    if p < n and s[p] == ".":
        p += 1
        while digits < 17 and p < n and "0" <= s[p] <= "9":
            number = number * 10.0 + (ord(s[p]) - 48)
            digits += 1
            decimals += 1
            p += 1
        while p < n and "0" <= s[p] <= "9":
            p += 1
        exponent -= decimals
    if digits == 0:
        raise ValueError(f"not a number: {s!r}")
    if negative:
        number = -number
    if p < n and s[p] in "eE":
        p += 1
        neg_exp = False
        if p < n and s[p] in "+-":
            neg_exp = s[p] == "-"
            p += 1
        e, k = 0, 0
        while k < 17 and p < n and "0" <= s[p] <= "9":
            e = e * 10 + (ord(s[p]) - 48)
            k += 1
            p += 1
        exponent += -e if neg_exp else e
    if exponent > 308:
        return -np.inf if negative else np.inf
    if exponent > 0:
        return number * _POW10[exponent]
    if exponent < -308:
        return 0.0 if exponent < -616 else number / _POW10[-308 - exponent] / _POW10[308]
    return number / _POW10[-exponent]


def exact_column(parsed, text) -> np.ndarray:
    """A float column as pandas read it (`parsed`), with every finite value re-parsed from its `text`."""
    out = np.asarray(parsed, dtype=np.float64).copy()
    for i, t in enumerate(text):
        if np.isfinite(out[i]):
            out[i] = precise_float(t)
    return out
