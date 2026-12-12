"""GLY: glycobiology.

Hepatocellular carcinoma against liver cirrhosis from the measured serum N-glycome of one patient: 62 glycan
compositions (MALDI peak areas, normalised within the patient, log1p-transformed and standardised on the training
cohort). Train, dev and test are three separate cohorts; a dense model with two class scores.
"""
from __future__ import annotations

import numpy as np

from ..families import Table


class SerumGlycomeHcc(Table):
    """GLY-01: a patient's serum N-glycan abundances -> hepatocellular carcinoma (hcc) or cirrhosis alone (lc)."""

    id, slug, title, domain = "GLY-01", "serum_nglycome_hcc", "Hepatocellular carcinoma (N-glycans)", "GLY"
    classes, primary, unit = ["lc", "hcc"], "auroc", "patient"

    def groups(self, split: str):
        with self.npz(split) as z:
            return np.asarray([str(u) for u in z["patient"]])

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted HCC {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} patients)")


TASKS = [SerumGlycomeHcc()]
