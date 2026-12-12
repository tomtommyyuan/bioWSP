"""ECG: electrocardiography. Named measurements of an ECG recording, in physical units, scored by the dense family.

ECG-01 types single beats of the MIT-BIH Arrhythmia Database (AAMI classes N, S, V, F), ECG-02 detects atrial
fibrillation in 30-second windows of the MIT-BIH Atrial Fibrillation Database, and ECG-03 scores PTB-XL records for
a myocardial-infarction statement from the ECGdeli measurements of PTB-XL+.
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Dense


class _Ecg(Dense):
    """Measurements of one beat, window or record; inputs are not standardised."""

    domain = "ECG"

    def synthetic(self) -> np.ndarray:
        """100 vectors drawn uniformly between each feature's 1st and 99th training percentile (counts and category
        codes rounded)."""
        m, rng, cols = self.meta, np.random.default_rng(1), []
        for f in m["features"]:
            lo, _, hi = m["feature_train_p01_p50_p99"][f]
            v = rng.uniform(lo, hi, size=100)
            cols.append(np.round(v) if m["feature_units"][f] in ("count", "code") else v)
        return np.stack(cols, axis=1)


class _EcgBinary(_Ecg):
    """Two class scores; AUPRC of logits[1] - logits[0] is reported with AUROC."""

    def metrics(self, out, y) -> dict:
        return super().metrics(out, y) | {"auprc": M.metric("auprc", out[:, 1] - out[:, 0], y)}


class BeatType(_Ecg):
    """17 measurements of a detected beat in lead MLII -> normal, supraventricular, ventricular or fusion beat."""

    id, slug, title = "ECG-01", "mitbih_beat_type", "Heartbeat type (MIT-BIH)"
    classes = ["normal", "supraventricular_ectopic", "ventricular_ectopic", "fusion"]
    primary, unit = "macro_f1", "patient"

    def report(self, m: dict) -> str:
        lines = [f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']:,} beats)", "",
                 f"{'class':<26}{'recall':>8}{'precision':>11}{'F1':>8}"]
        for c, r, p, f in zip(self.classes, m["recall"], m["precision"], m["f1"]):
            lines.append(f"{c:<26}{r:>8.3f}{p:>11.3f}{f:>8.3f}")
        lines += ["", "confusion matrix (rows: true class, columns: predicted class; class indices as in classes.txt)",
                  " " * 28 + "".join(f"{j:>7}" for j in range(len(self.classes)))]
        for i, row in enumerate(m["confusion"]):
            lines.append(f"{i} {self.classes[i]:<25}" + "".join(f"{v:>7}" for v in row))
        return "\n".join(lines)


class AtrialFibrillation(_EcgBinary):
    """14 RR-interval and pre-beat measurements of a 30-second window -> atrial fibrillation or another rhythm."""

    id, slug, title = "ECG-02", "afdb_af_rhythm", "Atrial fibrillation (MIT-BIH AFDB)"
    classes = ["other_rhythm", "atrial_fibrillation"]
    primary, unit = "auprc", "record"

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted atrial fibrillation {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} windows)")


class InfarctionStatement(_EcgBinary):
    """93 ECGdeli measurements of a 12-lead record -> whether it carries a myocardial-infarction statement."""

    id, slug, title = "ECG-03", "ptbxl_mi", "MI-related ECG label (PTB-XL)"
    classes = ["no_mi_statement", "mi_statement"]
    primary, unit = "auroc", "patient"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   AUPRC {m['auprc']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted positive {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} records)")


TASKS = [BeatType(), AtrialFibrillation(), InfarctionStatement()]
