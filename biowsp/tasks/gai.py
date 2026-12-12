"""GAI: gait analysis. Parkinson's disease against a control, from standardized summaries of the vertical
ground-reaction force under both feet during one usual-paced walk (PhysioNet Gait in Parkinson's Disease).
"""
from __future__ import annotations

from ..families import Table


class ParkinsonianGait(Table):
    """14 stride-timing, stance and load summaries of a walk -> Parkinson's disease or control."""

    id, slug, title, domain = "GAI-01", "parkinsonian_gait", "Parkinson disease from gait", "GAI"
    classes = ["control", "parkinsons"]
    primary, unit = "auroc", "subject"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   ({m['n']:,} subjects)")


TASKS = [ParkinsonianGait()]
