"""PCG: phonocardiography. Whether a heart murmur is present at a paediatric screening visit (CirCor DigiScope),
from standardized summaries of the heart sounds recorded at up to four auscultation locations. One item is a visit,
one unit a person; every person carries total weight 1 in the score.
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Table


class MurmurPresence(Table):
    """40 envelope and spectral summaries of a visit's recordings -> murmur present or absent."""

    id, slug, title, domain = "PCG-01", "heart_murmur_presence", "Heart murmur (CirCor DigiScope)", "PCG"
    classes = ["murmur_absent", "murmur_present"]
    primary, unit = "unit_weighted_auprc", "person"

    def evaluate(self, split: str, out, y) -> dict:
        m = super().evaluate(split, out, y)
        m["unweighted_auprc"] = M.metric("auprc", out, y)
        m["n_units"] = int(len(np.unique(self.groups(split))))
        return m

    def report(self, m: dict) -> str:
        return (f"patient-equal AUPRC {m['unit_weighted_auprc']:.4f}   "
                f"(unweighted AUPRC {m['unweighted_auprc']:.4f})   "
                f"{m['n']:,} visits from {m['n_units']:,} people")


TASKS = [MurmurPresence()]
