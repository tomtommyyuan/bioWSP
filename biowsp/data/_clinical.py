"""Train-only encoding of the clinical tables (breast cancer, natality, spirometry, treadmill).

A task's raw table has one row per item with `row_id`, `unit`, `group`, `split`, `target` and its allowed input
columns. Inputs are encoded with parameters fitted on the training rows only: a missing value is filled with the
training median, a column with any missing training value gets a 0/1 `missing__<column>` indicator (unscaled,
appended after the inputs), and every input is z-scored with the training mean and standard deviation.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd

from ._tables import SPLITS, read_csv

# The fixed hash salt of the published splits: its exact bytes decide every split.
PERSON_SALT = bytes.fromhex("7031312d636c696e6963616c2d76313a").decode()
STD_FLOOR = 1e-12
METADATA = frozenset({"row_id", "unit", "group", "split", "target",
                      "source_cohort", "survey_stratum", "survey_psu", "survey_weight"})


def person_split(unit) -> str:
    """Fixed 60/20/20 split of a person from a hash of their id."""
    u = int.from_bytes(hashlib.sha256((PERSON_SALT + str(unit)).encode()).digest()[:8], "big") / 2 ** 64
    return "train" if u < .6 else "dev" if u < .8 else "test"


def csv_roundtrip(frame: pd.DataFrame) -> pd.DataFrame:
    """The table as it reads back from its CSV file (the encoders see the values the file holds)."""
    return read_csv(io.StringIO(frame.to_csv(index=False)))


def select_inputs(frame: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """The allowed input columns, in order; any other column must be metadata."""
    missing = [c for c in inputs if c not in frame.columns]
    extra = [c for c in frame.columns if c not in inputs and c not in METADATA]
    if missing or extra:
        raise ValueError(f"table columns differ from the input list: missing {missing}, unknown {extra}")
    return frame.loc[:, inputs].apply(pd.to_numeric, errors="coerce")


def fit_encoder(train_inputs: pd.DataFrame, inputs: list[str]) -> dict:
    """Median imputation, the missingness-indicator set and scaling, from training rows only."""
    impute, scale, indicators = {}, {}, []
    for col in inputs:
        values = pd.to_numeric(train_inputs[col], errors="coerce").to_numpy(dtype=np.float64)
        observed = values[np.isfinite(values)]
        if not observed.size:
            raise ValueError(f"{col} has no finite training value")
        median = float(np.median(observed))
        impute[col] = median
        if values.size - observed.size:
            indicators.append(col)
        filled = np.where(np.isfinite(values), values, median)
        mean, std = float(filled.mean()), float(filled.std(ddof=0))
        scale[col] = (mean, 1.0 if std <= STD_FLOOR else std)
    return {"order": list(inputs), "impute": impute, "scale": scale, "indicators": indicators,
            "names": list(inputs) + ["missing__" + c for c in indicators]}


def encode(inputs: pd.DataFrame, params: dict) -> np.ndarray:
    """Impute, z-score, then append the indicators, with the stored training parameters only."""
    raw = {c: pd.to_numeric(inputs[c], errors="coerce").to_numpy(dtype=np.float64) for c in params["order"]}
    cols = []
    for col in params["order"]:
        values = raw[col]
        mean, std = params["scale"][col]
        cols.append((np.where(np.isfinite(values), values, params["impute"][col]) - mean) / std)
    for col in params["indicators"]:
        cols.append((~np.isfinite(raw[col])).astype(np.float64))
    matrix = np.asarray(np.column_stack(cols), dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite value in the encoded matrix")
    return matrix


def encode_table(frame: pd.DataFrame, inputs: list[str], *, regression: bool) -> tuple[dict, list[str]]:
    """Fit on the training rows, encode every split; return ({split: rows}, feature names)."""
    X = select_inputs(frame, inputs)
    params = fit_encoder(X.loc[(frame.split == "train").to_numpy()], inputs)
    parts = {}
    for split in SPLITS:
        mask = (frame.split == split).to_numpy()
        part = frame.loc[mask]
        parts[split] = {"X": encode(X.loc[mask], params),
                        "y": part.target.to_numpy(dtype=np.float64 if regression else np.int8),
                        "items": part.row_id.to_numpy(dtype=object).astype("U"),
                        "groups": part.group.to_numpy(dtype=object).astype("U")}
    return parts, params["names"]
