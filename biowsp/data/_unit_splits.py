"""Shared pieces of the metabolomics, heart-sound and gait preparations.

Splits are drawn over independent units by a fixed hash rank with exact whole-unit totals (optionally with
per-stratum quotas); features are encoded with training-only parameters: optional log1p, columns with no
finite training value dropped, training-median imputation, training z-scores.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ._tables import SPLITS, to_numeric

# The fixed hash salt of the published splits: its exact bytes decide every split.
SALT = bytes.fromhex("62696f7773702d7031312d6d65742d7369676e616c732d7631").decode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fetch_many(items, workers: int = 8) -> None:
    """Download many (url, dest, sha256) files once each, a few at a time."""
    from concurrent.futures import ThreadPoolExecutor

    from . import fetch

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda it: fetch(*it), list(items)):
            pass


def unique(values, name):
    a = list(map(str, values))
    require(len(a) == len(set(a)), f"duplicate {name}")
    require(all(a) and all(v != "nan" for v in a), f"missing {name}")
    return a


def numeric(frame):
    """Only explicit missing tokens are missing; malformed numbers fail."""
    z = frame.replace({"": np.nan, "NA": np.nan, "NaN": np.nan})
    a = np.column_stack([to_numeric(z[c].tolist(), errors="raise") for c in z.columns]).astype(float)
    require(not np.isinf(a).any(), "infinite measurement")
    return a


def checksums(path: Path) -> dict:
    """A SHA256SUMS file: {file name: digest}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        require(bool(re.fullmatch("[0-9a-f]{64}", digest)), "invalid SHA256SUMS")
        require(name not in out and ".." not in Path(name).parts, "duplicate/unsafe checksum key")
        out[name] = digest
    return out


def allocate(n, proportions):
    """Largest-remainder allocation of `n` over `proportions`."""
    p = np.array(proportions, float)
    q = p / p.sum() * n
    a = np.floor(q).astype(int)
    for k in sorted(range(len(a)), key=lambda j: (-(q[j] - a[j]), j))[:n - int(a.sum())]:
        a[k] += 1
    return a.tolist()


def split_groups(groups, fractions=(.6, .2, .2), task="fixture", strata=None):
    """Hash rank of the units, exact whole-unit totals; optional per-stratum quotas."""
    groups = list(map(str, groups))
    strata = ["all"] * len(groups) if strata is None else list(map(str, strata))
    per, seen = defaultdict(set), {}
    for g, s in zip(groups, strata, strict=True):
        require(g not in seen or seen[g] == s, "group crosses allocation strata")
        seen[g] = s
        per[s].add(g)
    keys = sorted(per)
    ranks = {s: sorted(per[s], key=lambda g: hashlib.sha256(f"{SALT}|{task}|{g}".encode()).hexdigest())
             for s in keys}
    n = len(seen)
    # Test and dev are rounded explicitly; train receives the remainder.
    nt, nd = round(n * fractions[2]), round(n * fractions[1])
    quotas_test = allocate(nt, [len(ranks[s]) for s in keys]) if nt else [0] * len(keys)
    remain = [len(ranks[s]) - k for s, k in zip(keys, quotas_test, strict=True)]
    quotas_dev = allocate(nd, remain) if nd else [0] * len(keys)
    assigned = {}
    for s, t, d in zip(keys, quotas_test, quotas_dev, strict=True):
        for i, g in enumerate(ranks[s]):
            assigned[g] = "test" if i < t else "dev" if i < t + d else "train"
    return np.array([assigned[g] for g in groups])


class Union:
    """Union-find over string ids; the lexicographically smaller root wins."""

    def __init__(self, ids):
        self.parent = {str(x): str(x) for x in ids}

    def find(self, x):
        x = str(x)
        require(x in self.parent, f"unknown linked ID: {x}")
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def transform(a, split, log_nonnegative):
    """Keep columns with a finite training value, median-impute and z-score, all from training rows only."""
    b = np.array(a, float, copy=True)
    if log_nonnegative:
        require((b[np.isfinite(b)] >= 0).all(), "negative log input")
        b = np.log1p(b)
    train = split == "train"
    keep = np.isfinite(b[train]).any(axis=0)
    b = b[:, keep]
    med = np.nanmedian(b[train], axis=0)
    b = np.where(np.isnan(b), med, b)
    mean, sd = b[train].mean(axis=0), b[train].std(axis=0)
    sd[sd == 0] = 1
    result = (b - mean) / sd
    require(np.isfinite(result).all(), "nonfinite transformed features")
    return result, keep


def encode_parts(X, y, ids, groups, split, names, *, log_nonnegative) -> tuple[dict, list[str]]:
    """Encode a whole table and cut it into the three splits: ({split: rows}, kept feature names)."""
    y = np.asarray(y)
    a, keep = transform(X, split, log_nonnegative)
    kept = [n for n, use in zip(names, keep.tolist(), strict=True) if use]
    parts = {}
    for part in SPLITS:
        ix = split == part
        require(set(y[ix]) == {0, 1}, f"{part} lacks both classes")
        parts[part] = {"X": a[ix].astype(np.float32), "y": y[ix],
                       "items": np.array(ids)[ix], "groups": np.array(groups)[ix]}
    return parts, kept
