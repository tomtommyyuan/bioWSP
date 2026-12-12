"""MOL: small-molecule properties.

The measured aqueous solubility (log10 mol/L) of an organic compound from 40 structural descriptors of its
standardised parent structure, computed with RDKit and given unscaled: a dense model with one output.
"""
from __future__ import annotations

import numpy as np

from ..families import Dense


class AqueousSolubility(Dense):
    """MOL-04: a compound's structural descriptors -> its measured aqueous solubility, logS."""

    id, slug, title, domain = "MOL-04", "aqsoldb_logs", "Aqueous solubility (AqSolDB)", "MOL"
    classes, primary, head, unit = ["logS"], "rmse", "scalar", "scaffold"

    def synthetic(self) -> np.ndarray:
        """Every descriptor uniform between its 1st and 99th training percentile, counts rounded to integers."""
        m, rng = self.meta, np.random.default_rng(1)
        cols = []
        for f in m["features"]:
            lo, _, hi = m["feature_train_p01_p50_p99"][f]
            v = rng.uniform(lo, hi, size=100)
            cols.append(np.round(v) if m["feature_is_integer"][f] else v)
        return np.stack(cols, axis=1)

    def report(self, m: dict) -> str:
        return (f"RMSE {m['rmse']:.4f}   MAE {m['mae']:.4f}   R^2 {m['r2']:.4f}   Spearman {m['spearman']:.4f}   "
                f"Pearson {m['pearson']:.4f}   ({m['n']:,} compounds)")


TASKS = [AqueousSolubility()]
