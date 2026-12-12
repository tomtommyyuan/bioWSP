"""EEG: electroencephalography. Named measurements of scalp EEG (band powers in dB, their shares, line length,
Hjorth descriptors, spectral entropy), in physical units, scored by the dense family.

EEG-01 stages 30-second polysomnogram epochs of Sleep-EDF, EEG-02 detects seizures in every 4-second window of the
CHB-MIT monitoring stream, and EEG-03 tells imagined left-fist from right-fist movement in PhysioNet motor-imagery
trials.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import metrics as M
from ..families import Dense, Table


class _Eeg(Dense):
    """Measurements of one epoch, window or trial; inputs are not standardised."""

    domain = "EEG"
    synthetic = Table.synthetic         # uniform between each feature's 1st and 99th training percentile


class SleepStage(_Eeg):
    """28 EEG, EOG and chin-EMG measurements of a 30-second epoch -> sleep stage W, N1, N2, N3 or REM."""

    id, slug, title = "EEG-01", "sleepedf_stage", "Sleep staging (Sleep-EDF)"
    classes = ["W", "N1", "N2", "N3", "REM"]
    primary, unit = "macro_f1", "subject"

    def report(self, m: dict) -> str:
        lines = [f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']:,} epochs)", "",
                 f"{'stage':<8}{'recall':>8}{'precision':>11}{'F1':>8}"]
        for c, r, p, f in zip(self.classes, m["recall"], m["precision"], m["f1"]):
            lines.append(f"{c:<8}{r:>8.3f}{p:>11.3f}{f:>8.3f}")
        lines += ["", "confusion matrix (rows: scored stage, columns: predicted stage; order as in classes.txt)",
                  " " * 8 + "".join(f"{c:>9}" for c in self.classes)]
        for c, row in zip(self.classes, m["confusion"]):
            lines.append(f"{c:<8}" + "".join(f"{v:>9}" for v in row))
        return "\n".join(lines)


class SeizureWindow(_Eeg):
    """37 amplitude, spectral and shape measurements of a 4-second window -> ictal or not."""

    id, slug, title = "EEG-02", "chbmit_ictal", "Ictal EEG detection (CHB-MIT)"
    classes = ["non_ictal", "ictal"]
    primary, unit = "auprc", "patient"

    def metrics(self, out, y) -> dict:
        return super().metrics(out, y) | {"auprc": M.metric("auprc", out, y),
                                          "prevalence": float(np.mean(np.asarray(y) == 1))}

    @functools.lru_cache(maxsize=4)
    def _stream(self, split: str) -> dict:
        with self.npz(split) as z:
            return {k: z[k] for k in ("file_index", "window", "ictal_fraction", "seizure")}

    def event_metrics(self, split: str, out) -> dict:
        """Seizures and false alarms, counting score > 0 as a flagged window. A seizure is found when a window that
        touches it is flagged; a false alarm is a run of consecutive flagged windows of one file none of which
        touches a seizure. Hours are those of the whole split."""
        a = self._stream(split)
        out = np.asarray(out)
        flag = (out[:, 1] - out[:, 0]) > 0
        touched = a["seizure"] >= 0
        first = flag.copy()
        same_run = (a["file_index"][1:] == a["file_index"][:-1]) & (a["window"][1:] == a["window"][:-1] + 1)
        first[1:] &= ~(flag[:-1] & same_run)
        run = np.cumsum(first)[flag]                             # 1-based run number of every flagged window
        hit = np.zeros(int(first.sum()) + 1, dtype=bool)
        np.logical_or.at(hit, run, touched[flag])
        hours = len(flag) * float(self.meta["window"]["seconds"]) / 3600
        false = int(first.sum() - hit.sum())
        return {"seizures": int(len(np.unique(a["seizure"][touched]))),
                "seizures_found": int(len(np.unique(a["seizure"][touched & flag]))),
                "false_alarms": false, "false_alarms_per_hour": false / hours, "hours": hours}

    def evaluate(self, split: str, out, y) -> dict:
        m = super().evaluate(split, out, y)
        if len(y) == len(self._stream(split)["window"]):          # event counts need the whole stream of the split
            m |= self.event_metrics(split, out)
        return m

    def report(self, m: dict) -> str:
        lines = [f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   "
                 f"({m['n']:,} windows, {100 * m['prevalence']:.3f}% ictal)",
                 f"counting score > 0 as flagged: sensitivity {m['sensitivity']:.3f}   "
                 f"specificity {m['specificity']:.4f}   windows flagged {100 * m['positive_rate']:.2f}%"]
        if "seizures" in m:
            lines.append(f"seizures with at least one flagged window: {m['seizures_found']} of {m['seizures']}   "
                         f"false alarms per hour: {m['false_alarms_per_hour']:.2f} "
                         f"({m['false_alarms']} in {m['hours']:.0f} h)")
        return "\n".join(lines)


class MotorImagery(_Eeg):
    """48 mu- and beta-band powers over the sensorimotor cortex during a trial -> imagined left or right fist."""

    id, slug, title = "EEG-03", "eegmmi_left_right", "Left/right motor imagery (EEG)"
    classes = ["left_fist", "right_fist"]
    primary, unit = "balanced_accuracy", "subject"

    def metrics(self, out, y) -> dict:
        return super().metrics(out, y) | {"balanced_accuracy": M.metric("balanced_accuracy", out, y)}

    def report(self, m: dict) -> str:
        return (f"balanced accuracy {m['balanced_accuracy']:.4f}   accuracy {m['accuracy']:.4f}   "
                f"recall left_fist {m['specificity']:.3f}   recall right_fist {m['sensitivity']:.3f}   "
                f"AUROC {m['auroc']:.4f}   predicted right_fist {100 * m['positive_rate']:.1f}%   ({m['n']:,} trials)")


TASKS = [SleepStage(), SeizureWindow(), MotorImagery()]
