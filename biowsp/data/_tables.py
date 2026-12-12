"""The split writer shared by the table-shaped tasks (one row = one item, with the independent unit it belongs to).

`write_splits` takes each split's rows and writes `{train,dev,test}.npz` with the arrays the task classes read

    X         (items, features) float32
    y         (items,)          int64 class index, or float64 target of a regression task
    unit_ids  (items,)          the scored item's id
    group     (items,)          the independent unit of the item

plus `features.txt` (one name per line), and returns the meta.json record: the feature list, each feature's
1st / 50th / 99th training percentile (synthetic inputs are drawn between the 1st and 99th) and a split census.
It refuses non-finite inputs, duplicated item ids, labels outside the declared classes and a unit in two splits.

Floats that pass through text (a source table, or a table written and read back) are re-parsed from their
text with `_csv.exact_column`, so they come out as on the x86-64 pandas that built the splits.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from ._csv import exact_column

SPLITS = ("train", "dev", "test")


def read_csv(source, **kwargs) -> pd.DataFrame:
    """`pd.read_csv` of a path or an `io.StringIO`, every float column re-parsed from its text (`exact_column`)."""
    if isinstance(source, io.StringIO):
        buffered = source.getvalue()
        text_source = lambda: io.StringIO(buffered)  # noqa: E731
    else:
        text_source = lambda: source  # noqa: E731
    frame = pd.read_csv(text_source(), **kwargs)
    floats = [c for c in frame.columns if frame[c].dtype.kind == "f"]
    if floats:
        keep = {k: v for k, v in kwargs.items() if k not in ("dtype", "na_values", "keep_default_na", "na_filter")}
        text = pd.read_csv(text_source(), dtype=str, na_filter=False, **keep)
        for c in floats:
            frame[c] = exact_column(frame[c].to_numpy(), text[c].tolist())
    return frame


def to_numeric(values, errors: str = "coerce") -> np.ndarray:
    """`pd.to_numeric` as float64, every finite value given as text re-parsed from it (`exact_column`)."""
    values = list(values)
    out = pd.to_numeric(pd.Series(values, dtype=object), errors=errors).to_numpy(dtype=np.float64, copy=True)
    idx = [i for i, t in enumerate(values) if isinstance(t, str)]
    if idx:
        out[idx] = exact_column(out[idx], [values[i] for i in idx])
    return out


def unit_weights(groups) -> np.ndarray:
    """`1 / n_unit` from the unit ids of one split; sums to the number of units."""
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    return 1.0 / np.bincount(inv, minlength=len(uniq)).astype(np.float64)[inv]


def weighted_median(y, weights) -> float:
    """Weighted median, midpoint at a half-weight boundary."""
    y, weights = np.asarray(y, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(y, kind="stable")
    ys, cumulative = y[order], np.cumsum(weights[order])
    half = float(weights.sum()) / 2
    j = int(np.searchsorted(cumulative, half - 1e-12, side="left"))
    if j + 1 < len(ys) and np.isclose(cumulative[j], half, rtol=0, atol=1e-12):
        return float((ys[j] + ys[j + 1]) / 2)
    return float(ys[j])


def write_splits(out: Path, parts: dict, features: list[str], *, classes: list[str] | None = None,
                 regression: bool = False) -> dict:
    """Write the three splits and features.txt into `out`; return the meta record.

    `parts[split]` is a dict with `X`, `y`, `items` (item ids) and `groups` (unit ids), rows in their final order.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    features = list(features)
    census, units, ids_seen = {}, {}, {}
    for split in SPLITS:
        d = parts[split]
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.float64 if regression else np.int64)
        ids = np.asarray([str(u) for u in d["items"]])
        group = np.asarray([str(u) for u in d["groups"]])
        if X.ndim != 2 or X.shape[1] != len(features):
            raise ValueError(f"{split}: X is {X.shape}, the panel has {len(features)} features")
        if not np.isfinite(X).all():
            raise ValueError(f"{split}: a feature is not finite")
        if not (len(y) == len(ids) == len(group) == len(X)):
            raise ValueError(f"{split}: the arrays do not have one entry per item")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"{split}: the item ids are not unique")
        if regression:
            if not np.isfinite(y).all():
                raise ValueError(f"{split}: a target is not finite")
        elif not set(np.unique(y).tolist()) <= set(range(len(classes or []))):
            raise ValueError(f"{split}: labels outside the declared classes {classes}")
        np.savez_compressed(out / f"{split}.npz", X=X, y=y, unit_ids=ids, group=group)
        units[split], ids_seen[split] = set(group.tolist()), set(ids.tolist())
        w = unit_weights(group)
        row = {"n": int(len(y)), "units": int(len(units[split])), "unit_weight_sum": float(w.sum())}
        if regression:
            row |= {"target_min": float(y.min()), "target_median": float(np.median(y)),
                    "target_unit_weighted_median": weighted_median(y, w), "target_max": float(y.max())}
        else:
            row |= {"labels": {str(c): int((y == i).sum()) for i, c in enumerate(classes or [])}}
        census[split] = row
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if units[a] & units[b]:
                raise ValueError(f"a unit is in both {a} and {b}: {sorted(units[a] & units[b])[:5]}")
            if ids_seen[a] & ids_seen[b]:
                raise ValueError(f"an item is in both {a} and {b}: {sorted(ids_seen[a] & ids_seen[b])[:5]}")
    # Training rows only: no dev or test value reaches a synthetic input.
    Xtr = np.asarray(parts["train"]["X"], dtype=np.float32).astype(np.float64)
    pct = {f: [float(np.percentile(Xtr[:, j], p)) for p in (1, 50, 99)] for j, f in enumerate(features)}
    (out / "features.txt").write_text("\n".join(features) + "\n")
    meta = {"features": features, "n_features": len(features), "feature_train_p01_p50_p99": pct, "split": census}
    if not regression:
        meta = {"classes": list(classes or [])} | meta
    return meta
