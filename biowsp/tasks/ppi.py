"""PPI: protein-protein interactions.

The measured change in binding free energy (kcal/mol; positive = weaker binding) that one amino-acid substitution
causes in a human protein complex, from 52 numbers describing the substitution and its place in the wild-type
structure of the complex: a dense model with one output.
"""
from __future__ import annotations

import numpy as np

from ..families import Table

AA = "ACDEFGHIKLMNPQRSTVWY"


class MutationDdg(Table):
    """PPI-02: one substitution in a human protein complex -> its measured ΔΔG of binding."""

    id, slug, title, domain = "PPI-02", "ppi_mutation_ddg", "Protein binding ΔΔG (SKEMPI 2.0)", "PPI"
    classes, primary, head, unit = ["ddg_kcal_mol"], "mae", "scalar", "homology component"

    def synthetic(self) -> np.ndarray:
        """Inputs uniform between their 1st and 99th training percentiles, one wild-type and one mutant residue."""
        m, rng = self.meta, np.random.default_rng(1)
        X = np.stack([rng.uniform(*[m["feature_train_p01_p50_p99"][f][i] for i in (0, 2)], size=100)
                      for f in m["features"]], axis=1)
        for offset in (0, len(AA)):
            X[:, offset:offset + len(AA)] = 0.0
            X[np.arange(100), offset + rng.integers(0, len(AA), size=100)] = 1.0
        return X

    def report(self, m: dict) -> str:
        return (f"MAE {m['mae']:.3f} kcal/mol   RMSE {m['rmse']:.3f}   R^2 {m['r2']:.4f}   "
                f"Spearman {m['spearman']:.4f}   Pearson {m['pearson']:.4f}   ({m['n']:,} measurements)")


TASKS = [MutationDdg()]
