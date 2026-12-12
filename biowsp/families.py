"""Tasks and the model families whose weights an agent writes.

A task's agent-facing card is a template in `tasks/cards/<ID>.md`; everything else about the task -- its data, the
parameter interface, the forward pass, the metrics and the dev report -- is a `Task` subclass in `tasks/<domain>.py`.

Model families (`build(features, classes)` returns the parameters, the evaluator owns the forward pass):

  Dense          out = W0 @ x + b + W2 @ relu(W1 @ x + b1)        hidden layer optional, H <= 64
  Conv           one convolutional layer over a sequence (K <= 64 filters of width <= 32), per-filter max or
                 mean pooling over a position range, linear head
  PairedConv     one shared Conv scorer f; prediction sign * (f(alt) - f(ref))   (variant effects)
  ResidueConv    Conv read out at every position of a sequence                    (per-residue labels)

Heads: two class scores (binary), C class scores (multiclass), one value (scalar) or C independent scores
(multilabel, labels -1 = unknown are masked).
"""
from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from . import config, metrics as M

DNA, RNA, PROTEIN = "ACGT", "ACGU", "ACDEFGHIKLMNPQRSTVWY"
CARDS = Path(__file__).resolve().parent / "tasks" / "cards"


def finite(name: str, a: Any, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"{name} has shape {a.shape}, expected {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def render_card(template: str, budget: int) -> str:
    """`{{#dev}}...{{/dev}}` is kept only with dev feedback (budget > 0), `{{^dev}}...{{/dev}}` only without it,
    and `{{N}}` is the budget. A tag alone on its line takes the line with it."""
    text = re.sub(r"(?m)^(\{\{[#^/]dev\}\})\n", r"\1", template)
    text = re.sub(r"\{\{#dev\}\}(.*?)\{\{/dev\}\}", lambda m: m.group(1) if budget > 0 else "", text, flags=re.S)
    text = re.sub(r"\{\{\^dev\}\}(.*?)\{\{/dev\}\}", lambda m: "" if budget > 0 else m.group(1), text, flags=re.S)
    return text.replace("{{N}}", str(budget))


def _summary(v) -> str:
    v = np.asarray(v, dtype=np.float64).ravel()
    return f"min {v.min():.4g}, median {np.median(v):.4g}, max {v.max():.4g}"


# ================================================================================================= the task
class Task:
    """One prediction problem: its data, card, parameter interface, forward pass and metrics."""

    id: str                     # e.g. "NUC-01"
    slug: str                   # e.g. "splice_donor"
    title: str                  # e.g. "Splice donor detection"
    domain: str                 # e.g. "NUC"
    classes: list[str]
    primary: str                # primary metric (metrics.py)
    head = "classes"            # classes | scalar | multilabel
    unit = "item"               # the independent unit of the test split
    gene_features = False       # check.py also rebuilds on a perturbed feature list (lookup by name)
    line_features = False       # features.txt holds one name per line (names may contain spaces)
    check_style = "logits"      # what check.py prints for class scores: "logits" or "summary" (check_summary)

    # ------------------------------------------------------------------------------------------ data
    @property
    def dir(self) -> Path:
        return config.DATA / self.id

    def features(self) -> list[str] | None:
        path = self.dir / "features.txt"
        if not path.exists():
            return None
        text = path.read_text()
        return [x for x in text.split("\n") if x] if self.line_features else text.split()

    @cached_property
    def meta(self) -> dict:
        path = self.dir / "meta.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def npz(self, split: str):
        return np.load(self.dir / f"{split}.npz", allow_pickle=False)

    def load(self, split: str):
        """(inputs, targets) of one split."""
        with self.npz(split) as z:
            return z["X"], z["y"]

    def groups(self, split: str):
        """The independent unit of every item of a split, where the primary metric needs it."""
        return None

    # ------------------------------------------------------------------------------------------ agent-facing
    def card(self, budget: int) -> str:
        return render_card((CARDS / f"{self.id}.md").read_text(), budget)

    def report(self, m: dict) -> str:
        """The dev report printed by `eval_dev.py` (aggregates only)."""
        if len(self.classes) == 2 and "auroc" in m:
            return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                    f"specificity {m['specificity']:.3f}   ({m['n']:,} items)")
        return f"{self.primary} {m[self.primary]:.4f}   ({m['n']:,} items)"

    # ------------------------------------------------------------------------------------------ model
    def validate(self, w: Any, n_features: int | None = None) -> dict:
        raise NotImplementedError

    def forward(self, w: dict, X) -> np.ndarray:
        raise NotImplementedError

    def synthetic(self):
        raise NotImplementedError

    def describe(self, w: dict) -> str:
        return ""

    def check_summary(self, out) -> str:
        out = np.asarray(out)
        if self.head == "scalar":
            return f"predictions on the synthetic inputs: {_summary(out)}"
        if self.head == "multilabel":
            return "labels predicted positive (score > 0) on the synthetic inputs: " + ", ".join(
                f"{c} {int(n)}" for c, n in zip(self.classes, (out > 0).sum(axis=0)))
        pred = np.bincount(np.argmax(out, axis=1), minlength=len(self.classes))
        return "predicted classes on the synthetic inputs: " + ", ".join(
            f"{c} {n}" for c, n in zip(self.classes, pred))

    # ------------------------------------------------------------------------------------------ metrics
    def metrics(self, out, y) -> dict:
        if self.head == "scalar":
            return M.regression_metrics(out, y)
        if self.head == "multilabel":
            return M.multilabel_metrics(out, y, self.classes)
        if len(self.classes) == 2:
            return M.binary_metrics(out, y)
        return M.multiclass_metrics(out, y, len(self.classes))

    def evaluate(self, split: str, out, y) -> dict:
        """All metrics of one split; a metric over independent units gets that split's units."""
        m = self.metrics(out, y)
        if self.primary in ("mean_group_spearman", "unit_weighted_auprc", "unit_weighted_mae"):
            m[self.primary] = M.metric(self.primary, out, y, self.groups(split))
        elif self.primary not in m:
            m[self.primary] = M.metric(self.primary, out, y)
        return m

    def __repr__(self) -> str:
        return f"<{self.id} {self.slug}>"


# ================================================================================================= dense
def ordered_dot(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x @ w.T with one fixed summation order, identical on every machine and for every row independently.

    The order is that of numpy's einsum dot kernel on x86-64, with which the scores of the fixed-order tasks were
    computed: two lanes (even and odd terms); blocks of eight terms, each added last pair first; then the remaining
    pairs (a lone last term paired with 0); then lane 0 + lane 1. Every product is rounded before it is added (no
    fused multiply-add), so the result does not depend on the CPU.
    """
    n, K = x.shape
    if K % 2:
        x, w = np.pad(x, ((0, 0), (0, 1))), np.pad(w, ((0, 0), (0, 1)))
    full = K // 8 * 8
    acc = np.zeros((n, len(w), 2))
    for s in [b + k for b in range(0, full, 8) for k in (6, 4, 2, 0)] + list(range(full, x.shape[1], 2)):
        acc = x[:, None, s:s + 2] * w[None, :, s:s + 2] + acc
    return 0.0 + (acc[..., 0] + acc[..., 1])


class Dense(Task):
    """out = W0 @ x + b + W2 @ relu(W1 @ x + b1); the hidden layer is optional (1 <= H <= max_hidden)."""

    max_hidden = 64
    fixed_order = False     # True: `ordered_dot`, a fixed and row-independent summation order; False: X @ W.T

    @property
    def n_out(self) -> int:
        return 1 if self.head == "scalar" else len(self.classes)

    def validate(self, w: Any, n_features: int | None = None) -> dict:
        if not isinstance(w, dict):
            raise ValueError(f"build() must return a dict, got {type(w).__name__}")
        extra = set(w) - {"W0", "b", "W1", "b1", "W2"}
        if extra:
            raise ValueError(f"unknown keys {sorted(extra)}; allowed: W0, b, W1, b1, W2")
        C, F = self.n_out, n_features or len(self.features())
        out = {"W0": finite("W0", w.get("W0", np.zeros((C, F))), (C, F)), "b": finite("b", w.get("b"), (C,))}
        hidden = [k for k in ("W1", "b1", "W2") if k in w]
        if hidden and len(hidden) != 3:
            raise ValueError("the hidden layer needs all of W1, b1 and W2 (or none of them)")
        if hidden:
            W1 = np.asarray(w["W1"], dtype=np.float64)
            H = W1.shape[0] if W1.ndim == 2 else -1
            if not 1 <= H <= self.max_hidden:
                raise ValueError(f"W1 must have shape (H, {F}) with 1 <= H <= {self.max_hidden}, got {W1.shape}")
            out.update(W1=finite("W1", W1, (H, F)), b1=finite("b1", w["b1"], (H,)), W2=finite("W2", w["W2"], (C, H)))
        return out

    def logits(self, w: dict, X) -> np.ndarray:
        if not self.fixed_order or hasattr(X, "tocsr"):
            out = np.asarray(X @ w["W0"].T) + w["b"]
            if "W1" in w:
                out = out + np.maximum(np.asarray(X @ w["W1"].T) + w["b1"], 0.0) @ w["W2"].T
            return out
        x = np.ascontiguousarray(X, dtype=np.float64)
        out = ordered_dot(x, w["W0"]) + w["b"]
        if "W1" in w:
            out = out + ordered_dot(np.maximum(ordered_dot(x, w["W1"]) + w["b1"], 0.0), w["W2"])
        return out

    def forward(self, w: dict, X) -> np.ndarray:
        out = self.logits(w, X)
        return out[:, 0] if self.head == "scalar" else out

    def describe(self, w: dict) -> str:
        parts = [f"W0 {w['W0'].shape} with {int(np.count_nonzero(w['W0']))} nonzero entries"]
        if "W1" in w:
            parts.append(f"hidden layer H={w['W1'].shape[0]}, W1 nonzero {int(np.count_nonzero(w['W1']))}")
        return "; ".join(parts)


class Table(Dense):
    """A dense task stored as one table per split: X, y and `group` (the independent unit of every row).

    Feature names are one per line (they may contain spaces); synthetic inputs are drawn uniformly between each
    feature's 1st and 99th training percentile as recorded in meta.json (no real row reaches a synthetic input).
    """

    line_features = True
    fixed_order = True

    def groups(self, split: str):
        with self.npz(split) as z:
            return np.asarray([str(u) for u in z["group"]])

    def synthetic(self) -> np.ndarray:
        m, rng = self.meta, np.random.default_rng(1)
        return np.stack([rng.uniform(*[m["feature_train_p01_p50_p99"][f][i] for i in (0, 2)], size=100)
                         for f in m["features"]], axis=1)


# ================================================================================================= sequences
def encode(seqs: list[str], alphabet: str, length: int, align: str = "left") -> np.ndarray:
    """Integer codes (n, length), -1 for padding and for any letter outside the alphabet."""
    lut = np.full(256, -1, dtype=np.int8)
    for i, c in enumerate(alphabet):
        lut[ord(c)] = i
    out = np.full((len(seqs), length), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        a = lut[np.frombuffer(s.upper().encode("ascii", "replace"), dtype=np.uint8)]
        a = a[:length] if align == "left" else a[-length:]
        if align == "left":
            out[i, :len(a)] = a
        else:
            out[i, length - len(a):] = a
    return out


def _conv(codes: np.ndarray, weight: np.ndarray, start: int, end: int) -> np.ndarray:
    """Valid correlation of a (w, A) filter with coded sequences at positions start..end-1: (n, end - start)."""
    w, A = weight.shape
    pad = np.concatenate([weight, np.zeros((w, 1))], axis=1)            # column A: the letter coded -1
    idx = np.where(codes < 0, A, codes).astype(np.intp)
    out = np.zeros((codes.shape[0], end - start), dtype=np.float64)
    for j in range(w):
        out += pad[j][idx[:, start + j: end + j]]
    return out


class Conv(Task):
    """One convolutional layer over integer-coded sequences, pooled per filter, linear head.

      a_k(t) = relu(sum_j weight_k[j, x[t + j]] + bias_k)        start_k <= t < end_k
      z_k    = max or mean of a_k over those positions
      out    = V @ z + b
    """

    alphabet = DNA
    length = 0
    max_filters, max_width = 64, 32
    check_style = "summary"

    @property
    def n_out(self) -> int:
        return {"classes": len(self.classes), "scalar": 1, "multilabel": len(self.classes)}[self.head]

    def _filter_keys(self) -> set:
        return {"weight", "bias", "pool", "start", "end"}

    def _filter_extra(self, k: int, f: dict, width: int) -> dict:
        T = self.length - width + 1
        pool, start, end = f.get("pool", "max"), f.get("start", 0), f.get("end", T)
        if pool not in ("max", "mean"):
            raise ValueError(f"filter {k}: pool must be 'max' or 'mean'")
        if not (isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer)) and 0 <= start < end <= T):
            raise ValueError(f"filter {k}: need integers 0 <= start < end <= {T} (got {start}, {end})")
        return {"pool": pool, "start": int(start), "end": int(end)}

    def validate(self, w: Any, n_features: int | None = None) -> dict:
        if not isinstance(w, dict) or set(w) - {"filters", "V", "b"} or "filters" not in w:
            raise ValueError("build() must return a dict with keys 'filters', 'V' and 'b'")
        fl, A = w["filters"], len(self.alphabet)
        if not isinstance(fl, list) or not 1 <= len(fl) <= self.max_filters:
            raise ValueError(f"'filters' must be a list of 1 to {self.max_filters} filters")
        out = []
        for k, f in enumerate(fl):
            if not isinstance(f, dict) or set(f) - self._filter_keys():
                raise ValueError(f"filter {k}: a dict with keys {', '.join(sorted(self._filter_keys()))}")
            W = np.asarray(f.get("weight"), dtype=np.float64)
            if W.ndim != 2 or W.shape[1] != A or not 1 <= W.shape[0] <= self.max_width:
                raise ValueError(f"filter {k}: weight must have shape (w, {A}) with 1 <= w <= {self.max_width}, "
                                 f"got {W.shape}")
            out.append({"weight": finite(f"filter {k} weight", W, W.shape),
                        "bias": float(finite(f"filter {k} bias", f.get("bias", 0.0), ())),
                        **self._filter_extra(k, f, W.shape[0])})
        K = len(out)
        return {"filters": out, "V": finite("V", w.get("V"), (self.n_out, K)), "b": finite("b", w.get("b"), (self.n_out,))}

    def pooled(self, w: dict, codes: np.ndarray) -> np.ndarray:
        z = np.zeros((codes.shape[0], len(w["filters"])), dtype=np.float64)
        for k, f in enumerate(w["filters"]):
            a = np.maximum(_conv(codes, f["weight"], f["start"], f["end"]) + f["bias"], 0.0)
            z[:, k] = a.max(axis=1) if f["pool"] == "max" else a.mean(axis=1)
        return z

    def forward(self, w: dict, X) -> np.ndarray:
        out = self.pooled(w, np.asarray(X)) @ w["V"].T + w["b"]
        return out[:, 0] if self.head == "scalar" else out

    def metrics(self, out, y) -> dict:
        m = super().metrics(out, y)
        if self.head == "classes" and len(self.classes) == 2:
            m["auprc"] = M.metric("auprc", out[:, 1] - out[:, 0], y)
        return m

    def synthetic(self):
        return np.random.default_rng(1).integers(0, len(self.alphabet), size=(100, self.length)).astype(np.int8)

    def describe(self, w: dict) -> str:
        widths = [f["weight"].shape[0] for f in w["filters"]]
        return f"{len(widths)} filters, widths {min(widths)}-{max(widths)}"


class PairedConv(Conv):
    """One shared scorer f applied to a reference and an alternate sequence (inputs (n, 2, L): ref, alt).

        delta = sign * (f(alt) - f(ref));   binary head: class scores (0, delta); scalar head: delta
    """

    sign = 1.0

    @property
    def n_out(self) -> int:
        return 1

    def score(self, w: dict, codes: np.ndarray) -> np.ndarray:
        return (self.pooled(w, codes) @ w["V"].T + w["b"])[:, 0]

    def forward(self, w: dict, X) -> np.ndarray:
        X = np.asarray(X)
        d = self.sign * (self.score(w, X[:, 1]) - self.score(w, X[:, 0]))
        return d if self.head == "scalar" else np.stack([np.zeros_like(d), d], axis=1)

    def synthetic(self):
        rng = np.random.default_rng(1)
        ref = rng.integers(0, len(self.alphabet), size=(100, self.length)).astype(np.int8)
        alt = ref.copy()
        pos = rng.integers(0, self.length, size=100)
        alt[np.arange(100), pos] = (alt[np.arange(100), pos] + rng.integers(1, len(self.alphabet), size=100)) % len(self.alphabet)
        return np.stack([ref, alt], axis=1)


class ResidueConv(Conv):
    """Conv read out at every position: a filter is centred on the position and optionally max/mean-pooled over an
    odd window of neighbours; out(t) = V @ z(t) + b. Inputs {"codes": (n, L), "known": (n, L)}; only known
    positions are scored, in row-major order."""

    max_window = 65

    def _filter_keys(self) -> set:
        return {"weight", "bias", "pool", "window"}

    def _filter_extra(self, k: int, f: dict, width: int) -> dict:
        pool, win = f.get("pool", "none"), f.get("window", 1)
        if pool not in ("none", "max", "mean"):
            raise ValueError(f"filter {k}: pool must be 'none', 'max' or 'mean'")
        if not (isinstance(win, (int, np.integer)) and 1 <= win <= self.max_window and win % 2 == 1):
            raise ValueError(f"filter {k}: window must be an odd integer from 1 to {self.max_window} (got {win})")
        return {"pool": pool, "window": int(win) if pool != "none" else 1}

    def per_position(self, w: dict, codes: np.ndarray) -> np.ndarray:
        n, L = codes.shape
        inside = codes >= 0
        z = np.zeros((n, L, len(w["filters"])), dtype=np.float64)
        for k, f in enumerate(w["filters"]):
            width = f["weight"].shape[0]
            c = (width - 1) // 2
            padded = np.full((n, L + width - 1), -1, dtype=codes.dtype)
            padded[:, c: c + L] = codes
            a = np.maximum(_conv(padded, f["weight"], 0, L) + f["bias"], 0.0)
            if f["pool"] != "none" and f["window"] > 1:
                r = f["window"] // 2
                fill = -np.inf if f["pool"] == "max" else 0.0
                ap = np.full((n, L + 2 * r), fill)
                ap[:, r: r + L] = np.where(inside, a, fill)
                win = np.lib.stride_tricks.sliding_window_view(ap, f["window"], axis=1)
                if f["pool"] == "max":
                    a = win.max(axis=2)
                else:
                    cnt = np.zeros((n, L + 2 * r))
                    cnt[:, r: r + L] = inside
                    a = win.sum(axis=2) / np.maximum(
                        np.lib.stride_tricks.sliding_window_view(cnt, f["window"], axis=1).sum(axis=2), 1.0)
            z[:, :, k] = np.where(inside, a, 0.0)
        return z

    def forward(self, w: dict, X: dict) -> np.ndarray:
        z = self.per_position(w, np.asarray(X["codes"]))
        return z[np.asarray(X["known"], dtype=bool)] @ w["V"].T + w["b"]

    def synthetic(self) -> dict:
        rng = np.random.default_rng(1)
        codes = rng.integers(0, len(self.alphabet), size=(20, min(self.length, 300))).astype(np.int8)
        for i, n in enumerate(rng.integers(40, codes.shape[1] + 1, size=20)):
            codes[i, n:] = -1
        return {"codes": codes, "known": codes >= 0}

    def describe(self, w: dict) -> str:
        return Conv.describe(self, w) + "; local pooling " + ", ".join(
            sorted({f"{f['pool']}{'' if f['pool'] == 'none' else f['window']}" for f in w["filters"]}))


def n_parameters(w: dict) -> dict:
    """Exact count of a validated model's coefficients, total and non-zero."""
    if "filters" in w:
        fl = w["filters"]
        tot = sum(f["weight"].size + 1 for f in fl) + int(np.size(w["V"])) + int(np.size(w["b"]))
        nz = (sum(int(np.count_nonzero(f["weight"])) + int(f["bias"] != 0) for f in fl)
              + int(np.count_nonzero(w["V"])) + int(np.count_nonzero(w["b"])))
        return {"total": int(tot), "nonzero": int(nz)}
    return {"total": sum(int(np.size(v)) for v in w.values()), "nonzero": sum(int(np.count_nonzero(v)) for v in w.values())}
