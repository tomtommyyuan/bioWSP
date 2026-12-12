"""3DG: three-dimensional genome organization. Pairs of CTCF sites, 5-kb bins of the genome and promoter-enhancer
fragment pairs, scored by a dense model from protein occupancy, motifs and histone marks; nothing measured from a
contact map is an input. Whole chromosomes are held out."""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Dense, Table


def _with_prevalence(m: dict, out, y) -> dict:
    """The binary metrics plus the AUPRC of the score and the share of positives."""
    out, y = np.asarray(out), np.asarray(y)
    return m | {"auprc": M.metric("auprc", out[:, 1] - out[:, 0], y), "prevalence": float(np.mean(y == 1))}


def _with_counts(m: dict, out, y) -> dict:
    """The binary metrics plus the AUPRC of the score and the class counts."""
    out, y = np.asarray(out), np.asarray(y)
    return m | {"auprc": M.metric("auprc", out[:, 1] - out[:, 0], y),
                "positives": int((y == 1).sum()), "negatives": int((y == 0).sum())}


class CtcfLoopPairing(Dense):
    """3DG-01: two occupied CTCF sites on one chromosome -> a loop of the published GM12878 loop callset."""

    id, slug, title = "3DG-01", "ctcf_loop_pairing", "CTCF chromatin-loop pairing"
    domain, primary, unit = "3DG", "auprc", "chromosome"
    classes = ["not_called", "called_loop"]
    fixed_order = True

    def load(self, split: str):
        with self.npz(split) as z:
            return z["X"].astype(np.float64), z["y"]

    def metrics(self, out, y) -> dict:
        return _with_prevalence(super().metrics(out, y), out, y)

    def synthetic(self) -> np.ndarray:
        # distance and occupancies uniform between training percentiles; per site a consistent motif state
        rng, n = np.random.default_rng(1), 100
        p, thr = self.meta["feature_train_p01_p50_p99"], self.meta["motif_scan"]["threshold_bits"]
        X = np.zeros((n, len(self.meta["features"])))
        X[:, 0] = rng.uniform(*[p["log10_distance_bp"][i] for i in (0, 2)], size=n)
        X[:, 1] = rng.uniform(*[p["occupancy_left"][i] for i in (0, 2)], size=n)
        X[:, 2] = rng.uniform(*[p["occupancy_right"][i] for i in (0, 2)], size=n)
        X[:, 3] = np.minimum(X[:, 1], X[:, 2])
        # columns of motif_bits_, motif_orientation_, motif_absent_ and motif_orientation_tied_ of each side
        for side, (bits, orient, absent, tied) in (("left", (4, 7, 10, 12)), ("right", (5, 8, 11, 13))):
            has = rng.random(n) < 0.8
            X[:, bits] = np.where(has, rng.uniform(thr, p[f"motif_bits_{side}"][2] + 1.0, size=n), 0.0)
            X[:, orient] = np.where(has, rng.choice([-1.0, 1.0], size=n), 0.0)
            X[:, absent] = (~has).astype(float)
            X[:, tied] = (has & (rng.random(n) < 0.02)).astype(float)
        X[:, 6] = np.minimum(X[:, 4], X[:, 5])
        X[:, 9] = ((X[:, 7] == 1) & (X[:, 8] == -1)).astype(float)
        return X

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   ({m['n']:,} candidate pairs, "
                f"{100 * m['prevalence']:.3f}% called)\ncounting score > 0 as a called loop: sensitivity "
                f"{m['sensitivity']:.3f}   specificity {m['specificity']:.4f}   predicted called "
                f"{100 * m['positive_rate']:.2f}%")


class TadBoundary(Table):
    """3DG-02: CTCF and cohesin occupancy and CTCF motif density around a 5-kb bin -> a strong insulation boundary."""

    id, slug, title = "3DG-02", "tad_boundary", "Strong chromatin insulation boundaries"
    domain, primary, unit = "3DG", "auprc", "chromosome"
    classes = ["not_a_boundary", "strong_boundary"]

    def metrics(self, out, y) -> dict:
        return _with_counts(super().metrics(out, y), out, y)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   "
                f"predicted boundary {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} bins, {m['positives']:,} boundaries / {m['negatives']:,} not)")


class EnhancerPromoterContact(Dense):
    """3DG-03: histone marks and distance of a promoter / candidate-enhancer fragment pair -> a detected contact."""

    id, slug, title = "3DG-03", "enhancer_promoter_contact", "Enhancer-promoter contact"
    domain, primary, unit = "3DG", "auprc", "chromosome"
    classes = ["not_detected", "detected"]
    fixed_order = True
    masks = ("bait_h3k4me1_present", "bait_h3k27ac_present")

    def load(self, split: str):
        with self.npz(split) as z:
            return z["X"].astype(np.float64), z["y"]

    def metrics(self, out, y) -> dict:
        return _with_prevalence(super().metrics(out, y), out, y)

    def synthetic(self) -> np.ndarray:
        # each scaled input uniform between its training 1st and 99th percentiles; the two promoter masks 0 or 1
        rng, pct = np.random.default_rng(1), self.meta["feature_train_p01_p50_p99"]
        return np.stack([rng.integers(0, 2, size=100).astype(np.float64) if f in self.masks
                         else rng.uniform(pct[f][0], pct[f][2], size=100) for f in self.meta["features"]], axis=1)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   ({m['n']:,} pairs, "
                f"{100 * m['prevalence']:.2f}% detected)\ncounting score > 0 as detected: sensitivity "
                f"{m['sensitivity']:.3f}   specificity {m['specificity']:.4f}   predicted detected "
                f"{100 * m['positive_rate']:.2f}%")


TASKS = [CtcfLoopPairing(), TadBoundary(), EnhancerPromoterContact()]
