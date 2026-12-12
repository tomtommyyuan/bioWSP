"""Evaluation metrics.

`metric(name, out, y, groups=None)` computes one primary metric. Every metric is implemented as a function of item
weights (`fn(w)`), so the same code gives the point estimate (`w = 1`) and bootstrap replicates (multiplicities).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

HIGHER_IS_BETTER = frozenset({"auroc", "auprc", "macro_auprc", "macro_f1", "accuracy", "balanced_accuracy", "mcc",
                              "spearman", "pearson", "r2", "mean_group_spearman", "mean_spectrum_cosine",
                              "unit_weighted_auprc"})
LOWER_IS_BETTER = frozenset({"mae", "mse", "rmse", "unit_weighted_mae"})
CONTINUOUS = frozenset({"spearman", "pearson", "r2", "mae", "mse", "rmse"})
NONFINITE = "the model produces NaN or infinite outputs"


def higher_is_better(name: str) -> bool:
    if name in HIGHER_IS_BETTER:
        return True
    if name in LOWER_IS_BETTER:
        return False
    raise ValueError(f"unknown metric {name!r}")


def best_index(name: str, values) -> int:
    """Index of the best value under the metric's direction (NaN never wins; ties go to the first)."""
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).any():
        raise ValueError(f"no finite {name} value")
    return int(np.nanargmax(v) if higher_is_better(name) else np.nanargmin(v))


def require_finite(out, where: str) -> np.ndarray:
    a = np.asarray(out)
    if not np.isfinite(a).all():
        raise ValueError(f"{NONFINITE} on {where} ({int((~np.isfinite(a)).sum())} of {a.size} values)")
    return a


# ----------------------------------------------------------------------------------------- weighted statistics
class _Auroc:
    """Mann-Whitney AUROC with ties counted one half."""

    def __init__(self, score, y):
        order = np.argsort(score, kind="mergesort")
        s = np.asarray(score)[order]
        self.order, self.y = order, np.asarray(y)[order]
        self.group = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])]) if len(s) else np.zeros(0, int)
        self.ng = int(self.group[-1]) + 1 if len(s) else 0

    def __call__(self, w) -> float:
        ws = w[self.order]
        wp = np.bincount(self.group, weights=ws * (self.y == 1), minlength=self.ng)
        wn = np.bincount(self.group, weights=ws * (self.y == 0), minlength=self.ng)
        below = np.cumsum(wn) - wn
        P, N = wp.sum(), wn.sum()
        return float((wp * (below + 0.5 * wn)).sum() / (P * N)) if P > 0 and N > 0 else float("nan")


class _MacroF1:
    def __init__(self, logits, y):
        self.C = logits.shape[1]
        self.code = np.asarray(y) * self.C + np.argmax(logits, axis=1)

    def __call__(self, w) -> float:
        conf = np.bincount(self.code, weights=w, minlength=self.C * self.C).reshape(self.C, self.C)
        tp = np.diag(conf)
        rec = np.divide(tp, conf.sum(1), out=np.zeros(self.C), where=conf.sum(1) > 0)
        pre = np.divide(tp, conf.sum(0), out=np.zeros(self.C), where=conf.sum(0) > 0)
        f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros(self.C), where=pre + rec > 0)
        return float(f1.mean())


class _BalancedAccuracy:
    """Mean recall over the classes present in the sample, from the argmax of the class scores."""

    def __init__(self, logits, y):
        self.C = logits.shape[1]
        self.code = np.asarray(y) * self.C + np.argmax(logits, axis=1)

    def __call__(self, w) -> float:
        conf = np.bincount(self.code, weights=w, minlength=self.C * self.C).reshape(self.C, self.C)
        n = conf.sum(1)
        return float(np.mean(np.diag(conf)[n > 0] / n[n > 0])) if (n > 0).any() else float("nan")


class _Accuracy:
    def __init__(self, logits, y):
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or len(logits) != len(y):
            raise ValueError(f"class scores {logits.shape} and classes {np.shape(y)} are not one row per item")
        require_finite(logits, "the scored items")
        self.right = (np.argmax(logits, axis=1) == np.asarray(y)).astype(np.float64)

    def __call__(self, w) -> float:
        n = w.sum()
        return float(np.sum(w * self.right) / n) if n > 0 else float("nan")


class _RowCosine:
    """Mean over rows of the cosine between prediction and target (a peptide's fragment spectrum).

    Target entries below zero do not exist (an impossible ion) and are outside both vectors; negative predictions
    count as zero. Rows whose target has no positive entry are not scored, for every model alike.
    """

    def __init__(self, pred, y):
        y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
        if pred.shape != y.shape or y.ndim != 2:
            raise ValueError(f"predictions {pred.shape} and targets {y.shape} are not one (rows, elements) array")
        if not np.isfinite(y).all():
            raise ValueError("a target is NaN or infinite")
        exists = y >= 0
        if (exists & ~np.isfinite(pred)).any():
            raise ValueError(f"{NONFINITE} on existing fragment ions")
        p = np.where(exists, np.maximum(pred, 0.0), 0.0)
        t = np.where(exists, y, 0.0)
        with np.errstate(over="ignore", under="ignore"):
            tt, pp = (t * t).sum(axis=1), (p * p).sum(axis=1)
        top = p.max(axis=1, initial=0.0)
        rescale = np.flatnonzero((~np.isfinite(pp) | (pp == 0)) & (top > 0))
        if len(rescale):
            p[rescale] /= top[rescale, None]
            pp[rescale] = (p[rescale] * p[rescale]).sum(axis=1)
        den = np.sqrt(tt * pp)
        cos = np.divide((p * t).sum(axis=1), den, out=np.zeros(len(y)), where=den > 0)
        self.scored = tt > 0
        self.cos = np.where(self.scored, cos, np.nan)

    def __call__(self, w) -> float:
        n = w[self.scored].sum()
        return float(np.sum(w[self.scored] * self.cos[self.scored]) / n) if n > 0 else float("nan")


class _MidRank:
    """Average ranks of the resampled copy described by multiplicities `w` (scipy.stats.rankdata at w = 1)."""

    def __init__(self, x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x, kind="mergesort")
        xs = x[order]
        g = np.concatenate([[0], np.cumsum(xs[1:] != xs[:-1])]).astype(np.int64) if len(xs) else np.zeros(0, np.int64)
        self.group = np.empty(len(x), dtype=np.int64)
        self.group[order] = g
        self.ng = int(g[-1]) + 1 if len(g) else 0

    def __call__(self, w):
        W = np.bincount(self.group, weights=w, minlength=self.ng)
        return ((np.cumsum(W) - W) + (W + 1.0) / 2.0)[self.group]


class _Continuous:
    """Spearman, Pearson, R2, MAE, MSE, RMSE and AUPRC (one step per distinct score) of a fixed score vector."""

    def __init__(self, name: str, score, y):
        self.name = name
        self.s = np.asarray(score, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        if name == "spearman":
            self.rank_s, self.rank_y = _MidRank(self.s), _MidRank(self.y)
        if name == "auprc":
            order = np.argsort(-self.s, kind="mergesort")
            ss = self.s[order]
            self.order = order
            self.group = (np.concatenate([[0], np.cumsum(ss[1:] != ss[:-1])]).astype(np.int64)
                          if len(ss) else np.zeros(0, np.int64))
            self.ng = int(self.group[-1]) + 1 if len(ss) else 0
            self.ypos = (np.asarray(y)[order] == 1).astype(np.float64)

    @staticmethod
    def _pearson(w, a, b, n) -> float:
        ca, cb = a - float(np.sum(w * a) / n), b - float(np.sum(w * b) / n)
        va, vb = float(np.sum(w * ca * ca)), float(np.sum(w * cb * cb))
        if vb == 0:
            return float("nan")
        if va == 0:
            return 0.0
        return float(np.sum(w * ca * cb) / np.sqrt(va * vb))

    def __call__(self, w) -> float:
        n = w.sum()
        if n <= 0:
            return float("nan")
        if self.name == "auprc":
            ws = w[self.order]
            tp = np.cumsum(np.bincount(self.group, weights=ws * self.ypos, minlength=self.ng))
            fp = np.cumsum(np.bincount(self.group, weights=ws * (1 - self.ypos), minlength=self.ng))
            total = tp[-1] if len(tp) else 0.0
            if total <= 0:
                return float("nan")
            rec = tp / total
            prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
            return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
        if self.name == "spearman":
            return self._pearson(w, self.rank_s(w), self.rank_y(w), n)
        d = self.s - self.y
        if self.name == "mae":
            return float(np.sum(w * np.abs(d)) / n)
        if self.name in ("mse", "rmse"):
            m = float(np.sum(w * d * d) / n)
            return float(np.sqrt(m)) if self.name == "rmse" else m
        if self.name == "r2":
            my = float(np.sum(w * self.y) / n)
            ss_tot = float(np.sum(w * (self.y - my) ** 2))
            return float("nan") if ss_tot == 0 else 1.0 - float(np.sum(w * (self.y - self.s) ** 2)) / ss_tot
        return self._pearson(w, self.s, self.y, n)


class _MacroAuprc:
    """Mean over labels of the AUPRC on items whose label is known (y in {1, 0}; -1 = not annotated)."""

    def __init__(self, logits, y):
        y = np.asarray(y)
        self.known = [np.flatnonzero(y[:, c] >= 0) for c in range(y.shape[1])]
        self.fns = [_Continuous("auprc", logits[k, c], y[k, c]) if len(k) else None for c, k in enumerate(self.known)]

    def per_label(self, w) -> list[float]:
        return [f(w[k]) if f is not None else float("nan") for f, k in zip(self.fns, self.known)]

    def __call__(self, w) -> float:
        v = np.asarray(self.per_label(w))
        return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")


class _GroupMean:
    """Mean over units of a within-unit statistic (e.g. Spearman within each locus)."""

    def __init__(self, inner: str, score, y, groups):
        if groups is None:
            raise ValueError("a group-mean metric needs the unit of every item")
        g = np.asarray(groups)
        self.idx = [np.flatnonzero(g == u) for u in np.unique(g)]
        s, t = np.asarray(score, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.fns = [_Continuous(inner, s[i], t[i]) for i in self.idx]

    def per_group(self, w) -> list[float]:
        return [f(w[i]) if w[i].sum() > 0 else float("nan") for f, i in zip(self.fns, self.idx)]

    def __call__(self, w) -> float:
        v = np.asarray(self.per_group(w))
        m = np.array([w[i].mean() for i in self.idx])
        ok = np.isfinite(v) & (m > 0)
        return float(np.sum(m[ok] * v[ok]) / np.sum(m[ok])) if ok.any() else float("nan")


class _UnitWeighted:
    """A statistic in which every independent unit (e.g. a person with repeated visits) carries total weight 1."""

    def __init__(self, base: str, logits, y, groups):
        if groups is None:
            raise ValueError("a unit-weighted metric needs the unit of every item")
        uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
        self.per_item = 1.0 / np.bincount(inv, minlength=len(uniq)).astype(np.float64)[inv]
        self.f = metric_fn(base, logits, y)

    def __call__(self, w) -> float:
        return float(self.f(np.asarray(w, dtype=np.float64) * self.per_item))


def _score(logits):
    return logits[:, 1] - logits[:, 0] if logits.ndim == 2 else logits


def metric_fn(name: str, out, y, groups=None) -> Callable[[np.ndarray], float]:
    """f(weights) -> metric `name` of the outputs `out` against `y`."""
    out = np.asarray(out, dtype=np.float64)
    if name == "macro_auprc":
        return _MacroAuprc(out, y)
    if name == "mean_spectrum_cosine":
        return _RowCosine(out, y)
    if name == "balanced_accuracy":
        return _BalancedAccuracy(out, y)
    if name == "accuracy":
        return _Accuracy(out, y)
    if name == "mean_group_spearman":
        return _GroupMean("spearman", _score(out), y, groups)
    if name in ("unit_weighted_auprc", "unit_weighted_mae"):
        return _UnitWeighted(name.removeprefix("unit_weighted_"), out, y, groups)
    if name == "auroc":
        return _Auroc(_score(out), y)
    if name == "macro_f1":
        return _MacroF1(out, y)
    if name in CONTINUOUS or name == "auprc":
        return _Continuous(name, _score(out), y)
    raise ValueError(f"unknown metric {name!r}")


def metric(name: str, out, y, groups=None) -> float:
    """Point estimate of metric `name`."""
    return metric_fn(name, out, y, groups)(np.ones(len(y)))


# ----------------------------------------------------------------------------------------- metric dictionaries
def auroc(score, y) -> float:
    """Mann-Whitney AUROC (rank formulation, ties one half)."""
    from scipy.stats import rankdata

    pos = np.asarray(y) == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(logits, y) -> dict[str, Any]:
    score = logits[:, 1] - logits[:, 0]
    pred = (score > 0).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"n": int(len(y)), "auroc": auroc(score, y), "accuracy": (tp + tn) / max(1, len(y)),
            "sensitivity": tp / max(1, tp + fn), "specificity": tn / max(1, tn + fp),
            "positive_rate": float(pred.mean()), "mcc": float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0,
            "confusion": [[tn, fp], [fn, tp]]}


def multiclass_metrics(logits, y, n_classes: int) -> dict[str, Any]:
    pred = np.argmax(logits, axis=1)
    conf = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(conf, (y, pred), 1)
    tp = np.diag(conf).astype(float)
    recall = np.divide(tp, conf.sum(1), out=np.zeros(n_classes), where=conf.sum(1) > 0)
    precision = np.divide(tp, conf.sum(0), out=np.zeros(n_classes), where=conf.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n_classes), where=precision + recall > 0)
    return {"n": int(len(y)), "accuracy": float(tp.sum() / max(1, len(y))), "macro_f1": float(f1.mean()),
            "recall": recall.tolist(), "precision": precision.tolist(), "f1": f1.tolist(), "confusion": conf.tolist()}


def regression_metrics(pred, y) -> dict[str, Any]:
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return {"n": int(len(y))} | {m: metric(m, pred, y) for m in ("r2", "rmse", "mae", "spearman", "pearson")}


def multilabel_metrics(logits, y, classes: list[str]) -> dict[str, Any]:
    one = np.ones(len(y))
    f = _MacroAuprc(np.asarray(logits, dtype=np.float64), y)
    per = f.per_label(one)
    aurocs = []
    for c in range(len(classes)):
        k = y[:, c] >= 0
        aurocs.append(metric("auroc", logits[k, c], y[k, c]) if 0 < int((y[k, c] == 1).sum()) < int(k.sum())
                      else float("nan"))
    return {"n": int(len(y)), "macro_auprc": f(one), "macro_auroc": float(np.nanmean(aurocs)),
            "auprc": dict(zip(classes, per)), "auroc": dict(zip(classes, aurocs)),
            "n_known": dict(zip(classes, (y >= 0).sum(axis=0).tolist())),
            "n_positive": dict(zip(classes, (y == 1).sum(axis=0).tolist()))}
