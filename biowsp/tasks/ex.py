"""EX: exercise physiology. The peak oxygen uptake (mL/kg/min) a person reaches later in a maximal treadmill test,
predicted from heart rate, treadmill speed and body size in the first four minutes of that test. One item is a
test, one unit a participant; every participant carries total weight 1 in the score.
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Table


class Vo2Peak(Table):
    """12 standardized inputs of the first four minutes -> the later peak VO2 in mL/kg/min."""

    id, slug, title, domain = "EX-04", "early_exercise_vo2peak", "Peak oxygen uptake (treadmill)", "EX"
    classes = ["vo2peak_ml_kg_min"]
    head, primary, unit = "scalar", "unit_weighted_mae", "participant"

    def evaluate(self, split: str, out, y) -> dict:
        m = super().evaluate(split, out, y)
        m["unweighted_mae"] = M.metric("mae", out, y)
        m["n_units"] = int(len(np.unique(self.groups(split))))
        return m

    def report(self, m: dict) -> str:
        return (f"participant-equal MAE {m['unit_weighted_mae']:.3f} mL/kg/min   "
                f"(unweighted MAE {m['unweighted_mae']:.3f})   R2 {m['r2']:.4f}   "
                f"{m['n']:,} tests from {m['n_units']:,} participants")


TASKS = [Vo2Peak()]
