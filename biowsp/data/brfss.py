"""CDC Behavioral Risk Factor Surveillance System (BRFSS) survey answers.

  CLN-01 diabetes  UCI 891 "CDC Diabetes Health Indicators" (BRFSS 2015, cleaned by its authors): diabetes from 21
                   answers; stratified 100,000 / 50,000 / rest
  CLN-05 brfss25   BRFSS 2025 recoded to the UCI table's 2015 coding (the same cleaning recipe, with the 2025 variable
                   names mapped back): coronary heart disease or myocardial infarction (_MICHD) from the other 21
                   variables; 40 / 20 / 40 within each class
"""
from __future__ import annotations

import tempfile
import urllib.error
import zipfile
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file
from ._splits import SEED, save, split_sorted, write_features

# ------------------------------------------------------------------------------------------------ CLN-01 diabetes
DIABETES_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
DIABETES_SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"
DIABETES_SPLIT = {"train": 100_000, "dev": 50_000}    # the rest (103,680) is the test set


def prepare_diabetes(out: Path) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    path = fetch(DIABETES_URL, raw("diabetes_data.csv"), DIABETES_SHA256)
    df = pd.read_csv(path)
    y = df["Diabetes_binary"].to_numpy(np.int64)
    feats = [c for c in df.columns if c not in ("ID", "Diabetes_binary")]
    X = df[feats].to_numpy(np.float32)
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, train_size=DIABETES_SPLIT["train"], stratify=y, random_state=SEED)
    dv, te = train_test_split(rest, train_size=DIABETES_SPLIT["dev"], stratify=y[rest], random_state=SEED)
    for split, ii in (("train", tr), ("dev", dv), ("test", te)):
        save(out, split, X=X[ii], y=y[ii])
    write_features(out, feats)
    ranges = {f: [float(df[f].min()), float(df[f].max()), int(df[f].nunique())] for f in feats}
    return {"source": "UCI ML Repository 891, CDC Diabetes Health Indicators (BRFSS 2015)",
            "raw": {"file": path.name, "sha256": DIABETES_SHA256, "url": DIABETES_URL},
            "classes": ["no_diabetes", "diabetes"], "features": feats, "ranges_min_max_nunique": ranges,
            "prevalence": float(y.mean()), "n": {"train": len(tr), "dev": len(dv), "test": len(te)}, "seed": SEED}


# ------------------------------------------------------------------------------------------------ CLN-05 brfss25
LLCP2025_URL = "https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip"
LLCP2025_SHA256 = "d26a8b391aa2966b58dc2a3ffddf8da050e9f38eb143d0f5ca7b3d21ece08f98"
LLCP2025_XPT_SHA256 = "d99262f8854f018a600c3538ee78e4308569af700abe6b92b36180336c24dec2"
FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth",
            "DiffWalk", "Sex", "Age", "Education", "Income"]  # the UCI table's order
# UCI name -> BRFSS 2025 variable (the successor of the 2015 variable the UCI table was built from)
MAP_2025 = {"Diabetes_012": "DIABETE4", "HighBP": "_RFHYPE6", "HighChol": "TOLDHI3", "CholCheck": "_CHOLCH3",
            "BMI": "_BMI5", "Smoker": "SMOKE100", "Stroke": "CVDSTRK3", "HeartDiseaseorAttack": "_MICHD",
            "PhysActivity": "_TOTINDA", "Fruits": "_FRTLT1A", "Veggies": "_VEGLT1A", "HvyAlcoholConsump": "_RFDRHV9",
            "AnyHealthcare": "_HLTHPL2", "NoDocbcCost": "MEDCOST1", "GenHlth": "GENHLTH", "MentHlth": "MENTHLTH",
            "PhysHlth": "PHYSHLTH", "DiffWalk": "DIFFWALK", "Sex": "SEXVAR", "Age": "_AGEG5YR", "Education": "EDUCA",
            "Income": "INCOME3"}
# The UCI table's cleaning, in its order: (UCI name, replace map, codes dropped after the replace). Row selection starts
# with dropna() over the 22 selected columns. BMI is _BMI5 / 100 rounded to an integer (pandas round: half to even).
RECIPE = [
    ("Diabetes_012", {2: 0, 3: 0, 1: 2, 4: 1}, (7, 9)),  # 0 no / only during pregnancy, 1 prediabetes, 2 diabetes
    ("HighBP", {1: 0, 2: 1}, (9,)),
    ("HighChol", {2: 0}, (7, 9)),
    ("CholCheck", {3: 0, 2: 0}, (9,)),
    ("BMI", None, ()),
    ("Smoker", {2: 0}, (7, 9)),
    ("Stroke", {2: 0}, (7, 9)),
    ("HeartDiseaseorAttack", {2: 0}, ()),
    ("PhysActivity", {2: 0}, (9,)),
    ("Fruits", {2: 0}, (9,)),
    ("Veggies", {2: 0}, (9,)),
    ("HvyAlcoholConsump", {1: 0, 2: 1}, (9,)),
    ("AnyHealthcare", {2: 0}, (7, 9)),
    ("NoDocbcCost", {2: 0}, (7, 9)),
    ("GenHlth", None, (7, 9)),
    ("MentHlth", {88: 0}, (77, 99)),
    ("PhysHlth", {88: 0}, (77, 99)),
    ("DiffWalk", {2: 0}, (7, 9)),
    ("Sex", {2: 0}, ()),
    ("Age", None, (14,)),
    ("Education", None, (9,)),
    ("Income", None, (77, 99)),
]
# The one 2025 coding that differs from 2015 in a variable the recipe keeps, mapped back before the recipe: INCOME3
# has 11 levels (8 = $75,000-<100,000, 9-11 above) -> 2015's 8 = "$75,000 or more". _HLTHPL2 already has the 2015
# codes (1 insured, 2 not insured; its 9 = unknown is dropped by the recipe).
PRE_2025 = {"Income": {9: 8, 10: 8, 11: 8}}
LABEL = "HeartDiseaseorAttack"
BRFSS25_SPLIT = {"train": 0.4, "dev": 0.2, "test": 0.4}
CODING_SOURCES = {"Diabetes_binary": "DIABETE4", **{f: MAP_2025[f] for f in FEATURES if f != LABEL}}


def read_llcp2025():
    """The recipe's 22 columns of LLCP2025.XPT, all records in file order (the XPT is unpacked to a temporary file)."""
    import pandas as pd

    dest = raw("brfss", "LLCP2025XPT.zip")
    try:
        zpath = fetch(LLCP2025_URL, dest, LLCP2025_SHA256)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"could not download {LLCP2025_URL} ({e}); download it in a browser from "
                           f"https://www.cdc.gov/brfss/annual_data/annual_2025.html and save it as {dest}") from e
    cols = list(MAP_2025.values())
    with tempfile.TemporaryDirectory(dir=zpath.parent) as tmp:
        xpt = Path(tmp) / "LLCP2025.XPT"
        with zipfile.ZipFile(zpath) as z:
            member = next(i for i in z.infolist() if i.filename.strip().upper() == "LLCP2025.XPT")
            with z.open(member) as src, open(xpt, "wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
        if sha256_file(xpt) != LLCP2025_XPT_SHA256:
            raise ValueError(f"{zpath}: the XPT inside differs from the published file")
        parts = []
        for chunk in pd.read_sas(xpt, format="xport", chunksize=100_000):
            missing = [c for c in cols if c not in chunk.columns]
            if missing:
                raise ValueError(f"LLCP2025.XPT: columns not in the file: {missing}")
            parts.append(chunk[cols].copy())
    return pd.concat(parts, ignore_index=True)


def clean(raw_cols):
    """The UCI cleaning on the 2025 columns -> DataFrame with Diabetes_012, Diabetes_binary and the 21 UCI features
    (integers), one row per kept respondent in file order."""
    m = MAP_2025
    df = raw_cols[[m[k] for k in m]].rename(columns={v: k for k, v in m.items()}).copy()
    df = df.dropna()
    for col, rep in PRE_2025.items():
        df[col] = df[col].replace(rep)
    for col, rep, drop in RECIPE:
        if col == "BMI":
            df[col] = df[col].div(100).round(0)
        elif rep:
            df[col] = df[col].replace(rep)
        if drop:
            df = df[~df[col].isin(drop)]
    df = df.astype(np.int64)
    # The binary table puts prediabetes in class 0: only diabetes is 1
    df.insert(1, "Diabetes_binary", (df["Diabetes_012"] == 2).astype(np.int64))
    return df.reset_index(drop=True)


def prepare_brfss25(out: Path) -> dict:
    """Label = HeartDiseaseorAttack (_MICHD); inputs = Diabetes_binary (diabetes; prediabetes in class 0) and the 20
    other features. Split 40/20/40 within each class (seed 0, respondents in file order)."""
    df = clean(read_llcp2025())
    X21 = df[FEATURES].to_numpy(np.float32).astype(np.float64)
    diab = df["Diabetes_binary"].to_numpy(np.int64)
    assert set(np.unique(diab)) == {0, 1}
    y = X21[:, FEATURES.index(LABEL)].astype(np.int64)
    assert set(np.unique(y)) == {0, 1}
    others = [f for f in FEATURES if f != LABEL]
    feats = ["Diabetes_binary"] + others
    X = np.column_stack([diab.astype(np.float64)] + [X21[:, FEATURES.index(f)] for f in others]).astype(np.float32)
    parts = split_sorted(y, BRFSS25_SPLIT, np.random.default_rng(SEED))
    n = {}
    for split, ii in parts.items():
        save(out, split, X=X[ii], y=y[ii], row=ii.astype(np.int64))
        n[split] = {"respondents": int(len(ii)), "positive": int(y[ii].sum()),
                    "counts": np.bincount(y[ii], minlength=2).tolist()}
    write_features(out, feats)
    bmi = X[:, feats.index("BMI")]
    return {"source": "CDC BRFSS 2025 LLCP (combined landline and cell phone), recoded to UCI 891's 2015 coding",
            "raw": {"file": "brfss/LLCP2025XPT.zip", "sha256": LLCP2025_SHA256, "xpt_sha256": LLCP2025_XPT_SHA256,
                    "url": LLCP2025_URL},
            "classes": ["no_chd_or_mi", "chd_or_mi"], "features": feats, "n_features": len(feats),
            "label": "HeartDiseaseorAttack = _MICHD (1: CVDINFR4 = 1 or CVDCRHD4 = 1; 0: both 2)",
            "split": BRFSS25_SPLIT, "n": n, "n_respondents": int(len(y)), "positive": int(y.sum()),
            "prevalence": float(y.mean()),
            "bmi_min_max": [int(bmi[parts["train"]].min()), int(bmi[parts["train"]].max())],
            "ranges_min_max": {f: [float(X[parts["train"], i].min()), float(X[parts["train"], i].max())]
                               for i, f in enumerate(feats)},
            "ranges_over": "training respondents only",
            "coding_sources": CODING_SOURCES,
            "extra_arrays": {"row": "row of the cleaned 2025 cohort (respondents in file order)"},
            "seed": SEED}


PREPARE = {"CLN-01": prepare_diabetes, "CLN-05": prepare_brfss25}
