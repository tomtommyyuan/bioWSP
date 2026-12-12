"""EX-04: peak VO2 later in a maximal treadmill test from its first four minutes (PhysioNet treadmill tests).

Source: "Treadmill Maximal Exercise Tests from the Exercise Physiology and Human Performance Lab of the University
of Malaga" (PhysioNet, v1.0.1, CC BY-NC-SA 4.0): per-test subject information and the breath-by-breath / beat-by-
beat measurements of each test.

One item is one test; the independent unit is the participant (a participant may have several tests), and the
split is a fixed hash of the participant id. The early window runs from the first speed above 5 km/h to 240 s
later; the inputs are body size and heart-rate / speed summaries of that window only. The target is the highest
complete trailing 30-point mean VO2 on a 1 s grid after the window, divided by body weight (mL/kg/min).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._clinical import csv_roundtrip, encode_table, person_split
from ._tables import read_csv, write_splits

URL = "https://physionet.org/files/treadmill-exercise-cardioresp/1.0.1/"
FILES = {"subject-info.csv": "e9ca5ba20eb1272df56c11d3e584ec3997d5484454812bd94966e58082415f16",
         "test_measure.csv": "3b5ed5586dc7412ccdfb26f804e29c06482a2a1df2060399c2731ebc68d4613d"}
INPUTS = ["age_years", "sex_code", "weight_kg", "height_cm", "hr_mean", "hr_sd", "hr_start_30sec",
          "hr_final_30sec", "hr_slope_per_min", "speed_mean_kmh", "speed_final_kmh", "speed_slope_kmh_per_min"]


def test_features(info, g):
    """(row, reason): the early-window inputs and the later VO2peak target of one test, or why it is excluded."""
    # Duplicate time rows collapse by median, using only the relevant channel at that time.
    g = g.groupby("time", as_index=False).median(numeric_only=True).sort_values("time")
    run = g.loc[g.Speed > 5, "time"]
    if run.empty:
        return None, "no_speed_above_5"
    onset = float(run.iloc[0])
    cutoff = onset + 240
    ends = g.loc[(g.time > onset) & (g.Speed <= 5), "time"]
    if ends.empty:
        return None, "no_return_to_walking"
    end = float(ends.iloc[0])
    if end <= cutoff + 30:
        return None, "no_30sec_later_exercise"
    early = g.loc[g.time.between(onset, cutoff)].copy()
    early = early.loc[early.HR.between(30, 240) & early.Speed.gt(5)]
    if len(early) < 20 or early.time.iloc[0] > onset + 10 or early.time.iloc[-1] < cutoff - 10 \
            or early.time.diff().max() > 15:
        return None, "insufficient_early_hr"
    later = g.loc[(g.time > cutoff) & (g.time < end) & g.VO2.gt(0), ["time", "VO2"]]
    if len(later) < 2:
        return None, "no_positive_later_vo2"
    grid = np.arange(np.ceil(cutoff) + 1, np.ceil(end), dtype=float)
    t, v = later.time.to_numpy(), later.VO2.to_numpy()
    idx = np.searchsorted(t, grid, side="left")
    exact = (idx < len(t)) & (t[np.minimum(idx, len(t) - 1)] == grid)
    valid = ((idx > 0) & (idx < len(t))) | exact
    left, right = np.clip(idx - 1, 0, len(t) - 1), np.clip(idx, 0, len(t) - 1)
    valid &= ((t[right] - t[left]) <= 10) | exact          # interpolate only across gaps of at most 10 s
    vv = np.interp(grid, t, v)
    vv[~valid] = np.nan
    mean = pd.Series(vv).rolling(30, min_periods=30).mean()
    if not mean.notna().any():
        return None, "no_complete_30sec_target_window"
    hr, tm = early.HR.to_numpy(), early.time.to_numpy() - onset
    feat = {"age_years": float(info.Age), "sex_code": float(info.Sex), "weight_kg": float(info.Weight),
            "height_cm": float(info.Height), "hr_mean": float(hr.mean()), "hr_sd": float(hr.std()),
            "hr_start_30sec": float(early.loc[early.time <= onset + 30, "HR"].mean()),
            "hr_final_30sec": float(early.loc[early.time > cutoff - 30, "HR"].mean()),
            "hr_slope_per_min": float(np.polyfit(tm / 60, hr, 1)[0]),
            "speed_mean_kmh": float(early.Speed.mean()), "speed_final_kmh": float(early.Speed.iloc[-1]),
            "speed_slope_kmh_per_min": float(np.polyfit(tm / 60, early.Speed, 1)[0])}
    if not all(np.isfinite(v) for v in feat.values()) or info.Weight <= 0:
        return None, "invalid_static_or_early_input"
    return dict(target=float(mean.max() / info.Weight), **feat), "ok"


def table(folder: Path) -> pd.DataFrame:
    """One row per usable test: row_id, unit, group, split, target and the inputs."""
    info = read_csv(folder / "subject-info.csv")
    m = read_csv(folder / "test_measure.csv")
    if not info.ID_test.is_unique:
        raise ValueError("duplicate test metadata")
    mapid = info.set_index("ID_test").ID.to_dict()
    if set(m.ID_test) != set(mapid) or any(m.groupby("ID_test").ID.nunique() != 1) \
            or any(mapid[k] != v for k, v in m.groupby("ID_test").ID.first().items()):
        raise ValueError("test/participant join mismatch")
    rows, meta = [], info.set_index("ID_test")
    for tid, g in m.groupby("ID_test", sort=True):
        row, _ = test_features(meta.loc[tid], g)
        if row:
            uid = "malaga:" + str(int(meta.loc[tid].ID))
            rows.append(dict(row_id="malaga_test:" + tid, unit=uid, group=uid, split=person_split(uid), **row))
    return pd.DataFrame(rows)


def prepare_ex04(out: Path) -> dict:
    folder = raw("treadmill")
    for name, sha in FILES.items():
        fetch(URL + name, folder / name, sha)
    frame = csv_roundtrip(table(folder))
    frame["target"] = pd.to_numeric(frame.target, errors="raise")
    parts, names = encode_table(frame, INPUTS, regression=True)
    meta = write_splits(out, parts, names, regression=True)
    return {"target": "peak VO2 after the early window, mL/kg/min", "unit": "participant"} | meta


PREPARE = {"EX-04": prepare_ex04}
