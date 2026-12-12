"""DEV: developmental genetics.

Whether a mouse knockout dies before embryonic day 9.5 or in a recorded later window, from seven measured features
of the gene's human ortholog (cell-line essentiality, adult tissue expression, paralogue count, transcript length)
and two masks of measured values: a dense model with two class scores. Genes are grouped into paralog families.
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Table


class EarlyLethality(Table):
    """DEV-01: a gene's measured features -> knockout lethality before E9.5 against a later lethal window."""

    id, slug, title, domain = "DEV-01", "early_embryonic_lethality", "Early mouse knockout lethality", "DEV"
    classes, primary, unit = ["later_window", "before_e9_5"], "auroc", "paralog family"

    def groups(self, split: str):
        with self.npz(split) as z:
            return np.asarray([str(u) for u in z["unit"]])

    def metrics(self, out, y) -> dict:
        m = super().metrics(out, y)
        score = np.asarray(out)[:, 1] - np.asarray(out)[:, 0]
        return m | {"auprc": M.metric("auprc", score, y), "positives": int(np.sum(np.asarray(y) == 1)),
                    "negatives": int(np.sum(np.asarray(y) == 0))}

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   AUPRC {m['auprc']:.4f}   accuracy {m['accuracy']:.4f}   "
                f"sensitivity {m['sensitivity']:.3f}   specificity {m['specificity']:.3f}   "
                f"predicted early {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} genes, {m['positives']:,} early / {m['negatives']:,} later)")


TASKS = [EarlyLethality()]
