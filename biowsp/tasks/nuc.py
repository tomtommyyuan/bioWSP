"""NUC: DNA sequence function. Windows of the human genome, classified by a one-layer convolutional model, and CTCF
motif sites, scored for occupancy by a dense model from the one-hot sequence window and chromatin accessibility."""
from __future__ import annotations

from typing import Any

import numpy as np

from .. import metrics as M
from ..families import Dense, Task, finite


class NTWindow(Task):
    """A Nucleotide Transformer benchmark task: a one-hot DNA window (L, 4), binary label.

    These tasks keep the float32 one-hot convolution with which their runs were scored."""

    domain, primary, unit = "NUC", "auroc", "window"
    length, max_filters, max_width = 600, 64, 32

    def validate(self, w: Any, n_features: int | None = None) -> dict:
        if not isinstance(w, dict) or set(w) - {"filters", "V", "b"} or "filters" not in w:
            raise ValueError("build() must return a dict with keys 'filters', 'V' and 'b'")
        fl = w["filters"]
        if not isinstance(fl, list) or not 1 <= len(fl) <= self.max_filters:
            raise ValueError(f"'filters' must be a list of 1 to {self.max_filters} filters")
        out = []
        for k, f in enumerate(fl):
            if not isinstance(f, dict) or set(f) - {"weight", "bias", "pool", "start", "end"}:
                raise ValueError(f"filter {k}: a dict with keys weight, bias, pool, start, end")
            W = np.asarray(f.get("weight"), dtype=np.float64)
            if W.ndim != 2 or W.shape[1] != 4 or not 1 <= W.shape[0] <= self.max_width:
                raise ValueError(f"filter {k}: weight must have shape (w, 4) with 1 <= w <= {self.max_width}, got {W.shape}")
            width = W.shape[0]
            pool, start, end = f.get("pool", "max"), f.get("start", 0), f.get("end", self.length - width + 1)
            if pool not in ("max", "mean"):
                raise ValueError(f"filter {k}: pool must be 'max' or 'mean'")
            if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= self.length - width + 1):
                raise ValueError(f"filter {k}: need integers 0 <= start < end <= {self.length - width + 1} (got {start}, {end})")
            out.append({"weight": finite(f"filter {k} weight", W, W.shape),
                        "bias": float(finite(f"filter {k} bias", f.get("bias", 0.0), ())), "pool": pool,
                        "start": start, "end": end})
        K = len(out)
        return {"filters": out, "V": finite("V", w["V"], (2, K)), "b": finite("b", w["b"], (2,))}

    def forward(self, w: dict, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32)
        pooled = np.zeros((X.shape[0], len(w["filters"])), dtype=np.float64)
        for k, f in enumerate(w["filters"]):
            width = f["weight"].shape[0]
            seg = X[:, f["start"]: f["end"] + width - 1, :]
            win = np.lib.stride_tricks.sliding_window_view(seg, (width, 4), axis=(1, 2))[:, :, 0]  # (n, T, w, 4)
            act = np.maximum(np.einsum("ntjc,jc->nt", win, f["weight"].astype(np.float32)) + f["bias"], 0.0)
            pooled[:, k] = act.max(axis=1) if f["pool"] == "max" else act.mean(axis=1)
        return pooled @ w["V"].T + w["b"]

    def synthetic(self) -> np.ndarray:
        rng = np.random.default_rng(1)
        return np.eye(4, dtype=np.uint8)[rng.integers(0, 4, size=(100, self.length))]

    def describe(self, w: dict) -> str:
        widths = [f["weight"].shape[0] for f in w["filters"]]
        return f"{len(widths)} filters, widths {min(widths)}-{max(widths)}"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted positive {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} windows)")


def _window(id_, slug, title, classes, length):
    return type(slug, (NTWindow,), {"id": id_, "slug": slug, "title": title, "classes": classes, "length": length})()


class MotifOccupancy(Dense):
    """NUC-14: the one-hot 101-bp window of a CTCF motif site and five DNase-seq measurements -> occupied in PC-3."""

    id, slug, title = "NUC-14", "tf_motif_occupancy", "CTCF motif-site occupancy (PC-3)"
    domain, primary, unit = "NUC", "auprc", "genomic block"
    classes = ["not_occupied", "occupied"]
    length = 101
    accessibility = ["dnase_motif", "dnase_100bp", "dnase_1kb", "dnase_peak", "dnase_peak_distance"]

    def load(self, split: str):
        with self.npz(split) as z:
            return z["X"].astype(np.float64), z["y"]

    def metrics(self, out, y) -> dict:
        out, y = np.asarray(out), np.asarray(y)
        return super().metrics(out, y) | {"auprc": M.metric("auprc", out[:, 1] - out[:, 0], y),
                                          "prevalence": float(np.mean(y == 1))}

    def synthetic(self) -> np.ndarray:
        # random windows; accessibility uniform between training percentiles (dnase_peak 0 or 1); float32 as stored
        rng, pct = np.random.default_rng(1), self.meta["feature_train_p01_p50_p99"]
        codes = rng.integers(0, 4, size=(100, self.length)).astype(np.int8)
        acc = np.stack([rng.integers(0, 2, size=100).astype(np.float64) if f == "dnase_peak"
                        else rng.uniform(pct[f][0], pct[f][2], size=100) for f in self.accessibility], axis=1)
        onehot = (codes[..., None] == np.arange(4)).reshape(100, self.length * 4).astype(np.float32)
        return np.concatenate([onehot, acc.astype(np.float32)], axis=1).astype(np.float64)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   ({m['n']:,} sites, {100 * m['prevalence']:.2f}% "
                f"occupied)\ncounting score > 0 as occupied: sensitivity {m['sensitivity']:.3f}   specificity "
                f"{m['specificity']:.4f}   predicted occupied {100 * m['positive_rate']:.2f}%")


TASKS = [
    _window("NUC-01", "splice_donor", "Splice donor detection", ["no_donor", "donor"], 600),
    _window("NUC-02", "splice_acceptor", "Splice acceptor detection", ["no_acceptor", "acceptor"], 600),
    _window("NUC-03", "promoter", "Promoter detection (all)", ["no_promoter", "promoter"], 300),
    _window("NUC-04", "promoter_tata", "TATA promoter detection", ["no_promoter", "promoter"], 300),
    _window("NUC-05", "promoter_no_tata", "TATA-less promoter detection", ["no_promoter", "promoter"], 300),
    _window("NUC-06", "enhancers", "Enhancer classification", ["no_enhancer", "enhancer"], 400),
    _window("NUC-07", "h3k4me3", "H3K4me3 peak prediction", ["no_H3K4me3", "H3K4me3"], 1000),
    _window("NUC-08", "h3k36me3", "H3K36me3 peak prediction", ["no_H3K36me3", "H3K36me3"], 1000),
    MotifOccupancy(),
]
