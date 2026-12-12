"""NHANES 2017-March 2020 pre-pandemic files: hepatic steatosis by the controlled attenuation parameter (CAP).

  CLN-07 hepatic_steatosis   median CAP >= 274 dB/m in the liver ultrasound transient elastography exam (FibroScan),
                             from routine blood tests, body measures, age, sex and reported diabetes status

Source: the NHANES 2017-March 2020 pre-pandemic data files (prefix P_), CDC / National Center for Health Statistics,
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/<FILE>.xpt: P_LUX (the elastography exam), P_DEMO, P_DIQ,
P_BIOPRO, P_CBC, P_GHB, P_GLU and P_BMX. Each XPT file is read as one table (every row and column as released,
nothing derived) and the tables are joined by participant (SEQN).

Items: participants with a complete exam (LUAXSTAT = 1), a recorded median CAP and every input of the hepatic
steatosis index and the fatty liver index measured (ALT, AST, BMI and the diabetes question answered yes, no or
borderline; triglycerides, GGT and waist circumference); the rule never reads the CAP value. Label: LUXCAPM >= 274 dB/m
(Eddowes et al. 2019, Table 2); `y_sensitivity` stores the 302 dB/m cut-off of the same study. Inputs: age, sex, the
two diabetes answers, 55 laboratory and body measurements in the units NHANES releases and one `<name>_missing`
indicator each; a measurement that was not made takes a fixed typical healthy adult value. Split: persons in ascending
order of sha256("0:" + SEQN), 60 / 20 / 20. The survey weights are not used.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "nhanes_steatosis"
TASK = "hepatic_steatosis"
SEED = 0
SPLITS = ("train", "dev", "test")
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt"
SHA256 = {  # file -> sha256 of the published XPT file
    "P_LUX": "0a8625bf308e2ae4ea36f7518d8532f058609b9d39ce86cb0642d306b23adced",
    "P_DEMO": "2e46c6c26bf77cd8989f64011ace12cbf42c0f3e03414eb59acc5328c8f87913",
    "P_DIQ": "79153f799fc2171792771c4aa250029c62807f14915f1f81405b03233b1e5ae3",
    "P_BIOPRO": "f242cb9f9da5787f77d81ffb02822350e01cea4adf072d23bc96eb008182010c",
    "P_CBC": "8a910eacc0fad8d3b817bb01699c5d90761c60be3b2daaaf025396b58de96ef8",
    "P_GHB": "dac9e423f56041c2ec46486cb16be16d3347e0a81a575985882ffad5a60e1195",
    "P_GLU": "91b83c46fb4707c431838159135e93693a0572bce54074f5a890f0ee104732b3",
    "P_BMX": "7038d0da3169420a4a3cbaec09ac586a701b38e1c7b925431b60e13ac24fed66",
}
FILES = tuple(SHA256)

# ---- the label
CAP_VARIABLE = "LUXCAPM"                   # "Median CAP, decibels per meter (dB/m)"
CAP_THRESHOLD = 274.0                      # dB/m: label 1 is a median CAP at or above it
CAP_SENSITIVITY_THRESHOLD = 302.0          # dB/m: a second definition, stored as y_sensitivity and never scored
COMPLETE_EXAM = 1                          # LUAXSTAT
MIN_COMPLETE_MEASURES, MAX_IQR_OVER_MEDIAN = 10, 30.0   # what LUAXSTAT = 1 means; checked on the file, not applied
COMPLETE_EXAM_TEXT = ("Complete exam (i.e., fasting time of at least 3 hours, 10 or more complete stiffness (E) "
                      "measures, and a liver stiffness interquartile (IQRe) range / median E < 30%)")  # P_LUX codebook
ADULT_AGE = 18                             # a sensitivity subset: age >= 18
CLASSES = ["cap_below_274", "cap_274_or_more"]

# ---- the inputs
BASE = ["age", "male", "told_diabetes", "told_borderline_diabetes"]   # never missing in the cohort
# The measurements: every analyte of BIOPRO (standard biochemistry profile), CBC (complete blood count), GHB
# (glycohemoglobin) and GLU (fasting glucose, fasting subsample) and the body measures of BMX, in conventional units.
# The last column is the value a measurement takes when it was not made: a typical healthy adult value (no statistic
# of the data).
MEASURES = [  # (feature name, NHANES variable, component, value if not measured)
    ("ALT", "LBXSATSI", "BIOPRO", 25), ("albumin", "LBXSAL", "BIOPRO", 4.2), ("ALP", "LBXSAPSI", "BIOPRO", 70),
    ("AST", "LBXSASSI", "BIOPRO", 25), ("bicarbonate", "LBXSC3SI", "BIOPRO", 25), ("BUN", "LBXSBU", "BIOPRO", 14),
    ("chloride", "LBXSCLSI", "BIOPRO", 102), ("CPK", "LBXSCK", "BIOPRO", 100), ("creatinine", "LBXSCR", "BIOPRO", 0.9),
    ("globulin", "LBXSGB", "BIOPRO", 2.8), ("serum_glucose", "LBXSGL", "BIOPRO", 95), ("GGT", "LBXSGTSI", "BIOPRO", 25),
    ("iron", "LBXSIR", "BIOPRO", 90), ("LDH", "LBXSLDSI", "BIOPRO", 150), ("osmolality", "LBXSOSSI", "BIOPRO", 280),
    ("phosphorus", "LBXSPH", "BIOPRO", 3.5), ("potassium", "LBXSKSI", "BIOPRO", 4.2),
    ("sodium", "LBXSNASI", "BIOPRO", 140), ("total_bilirubin", "LBXSTB", "BIOPRO", 0.6),
    ("calcium", "LBXSCA", "BIOPRO", 9.5), ("cholesterol", "LBXSCH", "BIOPRO", 180),
    ("total_protein", "LBXSTP", "BIOPRO", 7.0), ("triglycerides", "LBXSTR", "BIOPRO", 120),
    ("uric_acid", "LBXSUA", "BIOPRO", 5.0),
    ("WBC", "LBXWBCSI", "CBC", 7.0), ("lymphocyte_pct", "LBXLYPCT", "CBC", 30), ("monocyte_pct", "LBXMOPCT", "CBC", 7),
    ("neutrophil_pct", "LBXNEPCT", "CBC", 60), ("eosinophil_pct", "LBXEOPCT", "CBC", 2.5),
    ("basophil_pct", "LBXBAPCT", "CBC", 0.5), ("lymphocyte_count", "LBDLYMNO", "CBC", 2.1),
    ("monocyte_count", "LBDMONO", "CBC", 0.5), ("neutrophil_count", "LBDNENO", "CBC", 4.2),
    ("eosinophil_count", "LBDEONO", "CBC", 0.2), ("basophil_count", "LBDBANO", "CBC", 0.05),
    ("RBC", "LBXRBCSI", "CBC", 4.7), ("hemoglobin", "LBXHGB", "CBC", 14.0), ("hematocrit", "LBXHCT", "CBC", 42),
    ("MCV", "LBXMCVSI", "CBC", 90), ("MCHC", "LBXMC", "CBC", 33.5), ("MCH", "LBXMCHSI", "CBC", 30),
    ("RDW", "LBXRDW", "CBC", 13), ("platelets", "LBXPLTSI", "CBC", 250), ("MPV", "LBXMPSI", "CBC", 8.5),
    ("nucleated_RBC", "LBXNRBC", "CBC", 0),
    ("HbA1c", "LBXGH", "GHB", 5.4), ("fasting_glucose", "LBXGLU", "GLU", 95),
    ("weight", "BMXWT", "BMX", 70), ("height", "BMXHT", "BMX", 170), ("BMI", "BMXBMI", "BMX", 24),
    ("upper_leg_length", "BMXLEG", "BMX", 40), ("upper_arm_length", "BMXARML", "BMX", 37),
    ("arm_circumference", "BMXARMC", "BMX", 31), ("waist_circumference", "BMXWAIST", "BMX", 88),
    ("hip_circumference", "BMXHIP", "BMX", 100),
]
BASE_VARIABLES = {"age": "RIDAGEYR", "male": "RIAGENDR", "told_diabetes": "DIQ010", "told_borderline_diabetes": "DIQ010"}
DEMO_COLUMNS = ["RIDAGEYR", "RIAGENDR", "RIDSTATR", "RIDEXPRG", "SDMVSTRA", "SDMVPSU", "WTMECPRP"]
# The inputs each published index needs: every one of them must have been measured (the cohort rule).
HSI_NEEDS = {"ALT": "LBXSATSI", "AST": "LBXSASSI", "BMI": "BMXBMI"}                       # and DIQ010 in {1, 2, 3}
FLI_NEEDS = {"triglycerides": "LBXSTR", "GGT": "LBXSGTSI", "BMI": "BMXBMI", "waist_circumference": "BMXWAIST"}
DIABETES_ANSWERS = (1, 2, 3)               # DIQ010: yes, no, borderline (7 refused and 9 don't know are left out)
SPLIT_RULE = ("persons, each named by its decimal SEQN: units in ascending order of sha256('0:' + unit id); N units: "
              "N >= 250 -> 60/20/20; 100 <= N < 250 -> test = max(50, round(0.40 N)), dev = round(0.15 N), train = "
              "the rest; N < 100 -> 50/15/35. The first ranks are train, the next dev, the last test.")


def _raw(*parts) -> Path:
    return raw(SOURCE, *parts)


def features() -> list[str]:
    return BASE + [f for f, _, _, _ in MEASURES] + [f"{f}_missing" for f, _, _, _ in MEASURES]


# ------------------------------------------------------------------------------------------------ the split rule
def _rank(unit: str) -> str:
    return hashlib.sha256(f"{SEED}:{unit}".encode()).hexdigest()


def split_sizes(n: int) -> dict:
    """How many units each split gets (`round` is Python's)."""
    if n >= 250:
        n_dev = n_test = round(0.20 * n)
    elif n >= 100:
        n_test, n_dev = max(50, round(0.40 * n)), round(0.15 * n)
    else:
        n_test, n_dev = round(0.35 * n), round(0.15 * n)
    return {"train": n - n_dev - n_test, "dev": n_dev, "test": n_test}


def split_units(units) -> dict:
    """{unit id: split}. Units in ascending order of sha256("0:" + id): the first ranks are train, the next dev, the
    last test. Counts are by rank, so they are exact, and nothing depends on the order of the rows."""
    order = sorted({str(u) for u in units}, key=_rank)
    k = split_sizes(len(order))
    return {u: "train" if i < k["train"] else "dev" if i < k["train"] + k["dev"] else "test"
            for i, u in enumerate(order)}


# ------------------------------------------------------------------------------------------------ the source
def read_xpt(path: Path):
    """(DataFrame, {variable: SAS label}) of one XPT file: numeric codes kept, character variables decoded, SEQN int64."""
    import pandas as pd

    with pd.read_sas(path, format="xport", iterator=True) as r:
        labels = {x["name"].decode().strip(): x["label"].decode("latin-1").strip() for x in r.fields}
        df = r.read()
    for c in df.columns:  # character variables arrive as bytes
        if df[c].dtype == object:
            df[c] = df[c].map(lambda b: b.decode("latin-1") if isinstance(b, bytes) else b)
    if "SEQN" in df:
        df["SEQN"] = df["SEQN"].astype(np.int64)
    return df, labels


def extract() -> tuple[dict, dict]:
    """Each XPT file (downloaded once) as one table: every row and every column as released, nothing derived.
    Returns ({file: table}, {variable: SAS label})."""
    tables, labels = {}, {}
    for name, sha in SHA256.items():
        df, lab = read_xpt(fetch(URL.format(name=name), _raw(f"{name}.xpt"), sha))
        assert df["SEQN"].is_unique, f"{name}: SEQN is not unique"
        tables[name] = df
        labels.update(lab)
    return tables, labels


def cohort(tables: dict):
    """(the participants kept, sorted by SEQN, with the exam, the design and the input variables; the steps; who was
    left out and why). Every step reads the exam status or whether an input was measured, never a CAP value."""
    lux = tables["P_LUX"]
    assert lux["SEQN"].is_unique
    df = lux.merge(tables["P_DEMO"][["SEQN"] + DEMO_COLUMNS], on="SEQN", how="left", validate="one_to_one")
    df = df.merge(tables["P_DIQ"][["SEQN", "DIQ010"]], on="SEQN", how="left", validate="one_to_one")
    for comp in ("BIOPRO", "CBC", "GHB", "GLU", "BMX"):
        cols = [v for _, v, c, _ in MEASURES if c == comp]
        df = df.merge(tables[f"P_{comp}"][["SEQN"] + cols], on="SEQN", how="left", validate="one_to_one")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-30, 0.0)          # SAS transport files read zeros as 5.4e-79
    status = df["LUAXSTAT"].to_numpy()
    complete = status == COMPLETE_EXAM
    has_cap = complete & df[CAP_VARIABLE].notna().to_numpy()
    hsi = has_cap.copy()
    for v in HSI_NEEDS.values():
        hsi &= df[v].notna().to_numpy()
    hsi &= df["DIQ010"].isin(DIABETES_ANSWERS).to_numpy()
    fli = hsi.copy()
    for v in FLI_NEEDS.values():
        fli &= df[v].notna().to_numpy()
    steps = [("P_LUX rows: participants aged 12 or over who came to the examination", int(len(df))),
             ("complete exam (LUAXSTAT = 1)", int(complete.sum())),
             ("median CAP recorded (LUXCAPM)", int(has_cap.sum())),
             ("ALT, AST and BMI measured, DIQ010 yes / no / borderline (inputs of the hepatic steatosis index)",
              int(hsi.sum())),
             ("triglycerides, GGT and waist circumference measured (inputs of the fatty liver index)", int(fli.sum()))]
    left_out = {"partial exam (LUAXSTAT = 2: fasting time below 3 hours, fewer than 10 complete stiffness measures, "
                "or IQRe / median E of 30% or more)": int((status == 2).sum()),
                "not eligible for the exam (LUAXSTAT = 3)": int((status == 3).sum()),
                "exam not done (LUAXSTAT = 4)": int((status == 4).sum()),
                "complete exam without a median CAP": int((complete & ~has_cap).sum()),
                "ALT, AST or BMI not measured, or the diabetes question not answered yes, no or borderline":
                    int((has_cap & ~hsi).sum()),
                "triglycerides, GGT or waist circumference not measured": int((hsi & ~fli).sum())}
    assert sum(left_out.values()) + int(fli.sum()) == len(df)
    out = df[fli].sort_values("SEQN").reset_index(drop=True)
    return out, steps, left_out


def matrix(df) -> tuple[np.ndarray, np.ndarray]:
    """(X = [age, male, told_diabetes, told_borderline_diabetes, measurements, missing indicators], missing)."""
    meas = np.column_stack([df[v].to_numpy(np.float64) for _, v, _, _ in MEASURES])
    missing = np.isnan(meas)
    normal = np.array([float(x) for _, _, _, x in MEASURES])
    meas = np.where(missing, normal, meas)
    sex = df["RIAGENDR"].to_numpy(np.float64)
    assert np.isin(sex, [1, 2]).all()
    base = np.column_stack([df["RIDAGEYR"].to_numpy(np.float64), (sex == 1).astype(np.float64),
                            (df["DIQ010"] == 1).to_numpy(np.float64), (df["DIQ010"] == 3).to_numpy(np.float64)])
    X = np.hstack([base, meas, missing.astype(np.float64)])
    assert np.isfinite(X).all()
    return X, missing


def _save(out: Path, split: str, **arrays) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", **arrays)


def _p01_p50_p99(v) -> list[float]:
    return [float(np.percentile(v, q)) for q in (1, 50, 99)]


# ------------------------------------------------------------------------------------------------ prepare
def prepare_hepatic_steatosis(out: Path) -> dict:
    """Participants with a complete elastography exam, a recorded median CAP and the inputs of both indices; label =
    median CAP >= 274 dB/m. Persons are split 60 / 20 / 20 by the rank of sha256("0:" + SEQN). A measurement that is
    missing takes its `MEASURES` value and `<name>_missing` = 1."""
    tables, labels = extract()
    exam_variables = [c for c in tables["P_LUX"].columns if c != "SEQN"]
    used = sorted(set(BASE_VARIABLES.values()) | {v for _, v, _, _ in MEASURES})
    assert all(v in labels for v in used + exam_variables + DEMO_COLUMNS), "a variable has no label in its file"
    assert not set(used) & set(exam_variables), "a variable of the elastography file is an input"

    df, steps, left_out = cohort(tables)
    # what the cohort rule promises, on every participant kept (the exam status and inputs; no CAP threshold)
    assert (df["LUAXSTAT"] == COMPLETE_EXAM).all() and df[CAP_VARIABLE].notna().all()
    assert (df["LUANMVGP"] >= MIN_COMPLETE_MEASURES).all() and (df["LUXSIQRM"] < MAX_IQR_OVER_MEDIAN).all()
    assert df["RIDAGEYR"].between(12, 80).all() and df["RIAGENDR"].isin([1, 2]).all()
    assert (df["RIDSTATR"] == 2).all() and not (df["RIDEXPRG"] == 1).any()      # examined; none pregnant
    for v in ("LBXSASSI", "LBXSTR", "LBXSGTSI"):                                # a ratio and two logarithms
        assert (df[v] > 0).all(), f"{v} is not positive for every participant"
    cap = df[CAP_VARIABLE].to_numpy(np.float64)
    assert ((cap >= 100) & (cap <= 400)).all()                                  # the device's range
    y = (cap >= CAP_THRESHOLD).astype(np.int64)
    y_sens = (cap >= CAP_SENSITIVITY_THRESHOLD).astype(np.int64)
    feats = features()
    X, missing = matrix(df)
    assert X.shape == (len(df), len(feats)) and np.isfinite(X).all()
    seqn = df["SEQN"].to_numpy(np.int64)
    part = split_units(seqn)
    split = np.array([part[str(s)] for s in seqn])
    age = df["RIDAGEYR"].to_numpy(np.float64)
    wand = np.array(df["LUAPNME"].astype(str).tolist(), dtype=str)        # "M" or "XL"; a fixed-width array
    assert set(wand) <= {"M", "XL"}
    k, b = len(MEASURES), len(BASE)
    per = {}
    for sp in SPLITS:
        ii = np.flatnonzero(split == sp)
        _save(out, sp, X=X[ii].astype(np.float64), y=y[ii], seqn=seqn[ii], y_sensitivity=y_sens[ii],
              cap=cap[ii], cap_iqr=df["LUXCPIQR"].to_numpy(np.float64)[ii], wand=wand[ii],
              stratum=df["SDMVSTRA"].to_numpy(np.int64)[ii], psu=df["SDMVPSU"].to_numpy(np.int64)[ii],
              exam_weight=df["WTMECPRP"].to_numpy(np.float64)[ii])
        per[sp] = {"n": int(len(ii)), "units": int(len(set(seqn[ii].tolist()))), "positive": int(y[ii].sum()),
                   "counts": np.bincount(y[ii], minlength=2).tolist(),
                   "positive_at_sensitivity_threshold": int(y_sens[ii].sum()),
                   "aged_12_to_17": int((age[ii] < ADULT_AGE).sum()),
                   "aged_18_or_over": {"n": int((age[ii] >= ADULT_AGE).sum()),
                                       "positive": int(y[ii][age[ii] >= ADULT_AGE].sum())},
                   "wand": {str(w): int((wand[ii] == w).sum()) for w in sorted(set(wand.tolist()))},
                   "not_measured": {f: int(c) for (f, _, _, _), c in zip(MEASURES, missing[ii].sum(axis=0)) if c}}
    assert sum(v["units"] for v in per.values()) == len(set(seqn.tolist())) == len(df)       # person-disjoint
    (out / "features.txt").write_text("\n".join(feats) + "\n")

    tr = split == "train"
    Xtr, miss_tr = X[tr], missing[tr]
    stats_tr = {f: _p01_p50_p99(Xtr[:, i]) for i, f in enumerate(BASE)}
    measures = []
    for i, (f, v, c, x) in enumerate(MEASURES):
        made = ~miss_tr[:, i]
        assert made.any(), f"{f} was measured in no training participant"
        stats_tr[f] = _p01_p50_p99(Xtr[made, b + i])
        measures.append({"feature": f, "variable": v, "component": c, "label": labels[v],
                         "unit": re.search(r"\(([^()]*)\)\s*$", labels[v]).group(1), "value_if_missing": x,
                         "measured_train": float(made.mean()),
                         "direction": "the measured value itself: a larger number is more of what was measured"})
    for i, (f, _, _, _) in enumerate(MEASURES):
        stats_tr[f"{f}_missing"] = _p01_p50_p99(Xtr[:, b + k + i])
    assert set(stats_tr) == set(feats)
    return {
        "task": TASK, "pid": "CLN-07",
        "source": {
            "name": "NHANES 2017-March 2020 pre-pandemic data files (prefix P_), CDC / National Center for Health "
                    "Statistics",
            "url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/<FILE>.xpt",
            "files": {f"{f}.xpt": {"url": URL.format(name=f), "sha256": SHA256[f]} for f in FILES},
            "terms": "NCHS Data User Agreement (https://www.cdc.gov/nchs/policy/data-user-agreement.html): "
                     "statistical reporting and analysis only; no attempt to identify a person; no linkage with "
                     "individually identifiable data"},
        "classes": CLASSES, "features": feats, "n_features": len(feats),
        "label": {"variable": CAP_VARIABLE, "variable_label": labels[CAP_VARIABLE],
                  "rule": f"1 if {CAP_VARIABLE} >= {CAP_THRESHOLD:g} dB/m, else 0",
                  "threshold_db_per_m": CAP_THRESHOLD,
                  "threshold_source": "Eddowes et al. 2019, Gastroenterology 156:1717-1730 (doi:10.1053/j.gastro.2019.01.042), "
                                      "Table 2: the cut-off with a sensitivity of 0.90 for steatosis of grade S1 or more",
                  "exam": {"status": f"LUAXSTAT = {COMPLETE_EXAM}", "definition": COMPLETE_EXAM_TEXT,
                           "complete_measures_min_in_cohort": int(df["LUANMVGP"].min()),
                           "iqr_over_median_max_in_cohort": float(df["LUXSIQRM"].max()),
                           "cap_criterion": "a recorded median CAP; no criterion on the CAP interquartile range"}},
        "label_sensitivity": {
            "second_cut_off": {"array": "y_sensitivity", "rule": f"1 if {CAP_VARIABLE} >= {CAP_SENSITIVITY_THRESHOLD:g} dB/m",
                               "threshold_db_per_m": CAP_SENSITIVITY_THRESHOLD,
                               "source": "Eddowes et al. 2019, abstract and Table 2: the cut-off that maximises "
                                         "Youden's index for steatosis of grade S1 or more"},
            "adults": {"rule": f"the participants with age >= {ADULT_AGE} (the input `age`)",
                       "why": "the cut-off was derived in adults (Eddowes 2019) and the fatty liver index in "
                              "adults aged 18 to 75 (Bedogni 2006)"},
            "stored_for_later": ["cap (median CAP, dB/m)", "cap_iqr (CAP interquartile range, dB/m)",
                                 "wand (M or XL)", "stratum, psu, exam_weight (the survey design)"]},
        "exam_variables_never_inputs": exam_variables,
        "eligibility_steps": steps, "left_out": left_out,
        "n_source_records": int(len(tables["P_LUX"])), "n": int(len(df)), "split": per, "split_rule": SPLIT_RULE,
        "unit": "person (SEQN); one item per person",
        "seqn_range_of_the_release": [int(tables["P_DEMO"]["SEQN"].min()), int(tables["P_DEMO"]["SEQN"].max())],
        "age": {"eligibility": "the exam's own: 12 years and over", "min": float(age.min()), "max": float(age.max()),
                "top_code": "80 = 80 years and over"},
        "survey_design": {"weights": "not used (participants unweighted); WTMECPRP is stored as exam_weight and never "
                                     "read by a metric",
                          "strata": int(df["SDMVSTRA"].nunique()),
                          "stratum_psu_cells": int(df.groupby(["SDMVSTRA", "SDMVPSU"]).ngroups)},
        "measures": measures,
        "base_inputs": {"age": "RIDAGEYR", "male": "RIAGENDR == 1", "told_diabetes": "DIQ010 == 1",
                        "told_borderline_diabetes": "DIQ010 == 3"},
        "base_labels": {v: labels[v] for v in ("RIDAGEYR", "RIAGENDR", "DIQ010")},
        "base_direction": {"age": "years; a larger number is older (80 = 80 or over)", "male": "1 male, 0 female",
                           "told_diabetes": "1 = answered yes", "told_borderline_diabetes": "1 = answered borderline"},
        "base_train_share": {f: float(Xtr[:, i].mean()) for i, f in enumerate(BASE) if f != "age"},
        "feature_train_p01_p50_p99": {f: stats_tr[f] for f in feats},
        "feature_statistics_over": "the training participants; for a measurement, those in whom it was made",
        "training_fitted_constants": "none: no fill, scale or selection is fitted",
        "index_inputs_required": {"hepatic_steatosis_index": {**HSI_NEEDS, "told_diabetes": "DIQ010 in (1, 2, 3)"},
                                  "fatty_liver_index": FLI_NEEDS},
        "not_inputs": ["every variable of P_LUX (CAP, CAP interquartile range, liver stiffness and its spread, the "
                       "wand, the measurement counts, the status and reason codes)",
                       "reported liver disease, alcohol use, hepatitis markers and medication (files not read)",
                       "the fasting time, race and ethnicity, the survey weights and design variables"],
        "preprocessing": "conventional units as released; a measurement not made for a participant takes "
                         "value_if_missing and <name>_missing = 1; values with |v| < 1e-30 (SAS transport zeros) "
                         "are 0. No other cleaning.",
        "seed": SEED}


PREPARE = {"CLN-07": prepare_hepatic_steatosis}
