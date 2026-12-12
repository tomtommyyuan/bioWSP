"""CLN-04 nhanes_fib4: liver stiffness on transient elastography (NHANES, CDC/NCHS) from routine blood tests.

Adults with a complete FibroScan exam (LUX) and complete FIB-4 / NAFLD-fibrosis-score inputs; label = median liver
stiffness >= 8.0 kPa. Train and dev: the 2017-March 2020 pre-pandemic cohort (P_ files), 80 / 20 within each class
(seed 0, participants sorted by SEQN). Test: all of the August 2021-August 2023 cohort (_L files). Inputs: age, sex,
the diabetes question and every laboratory analyte and body measure present in both cycles; a measurement that was
not made takes a typical healthy adult value and `<name>_missing` = 1.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED, save, split_sorted, write_features

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}"
CYCLES = {"2017-2020": ("P_", "", 2017), "2021-2023": ("", "_L", 2021)}   # cycle -> (file prefix, suffix, URL year)
TRAIN_CYCLE, TEST_CYCLE = "2017-2020", "2021-2023"
COMPONENTS = ("LUX", "DEMO", "DIQ", "BIOPRO", "CBC", "GHB", "GLU", "BMX")
SHA256 = {  # file: sha256
    "P_LUX.xpt": "0a8625bf308e2ae4ea36f7518d8532f058609b9d39ce86cb0642d306b23adced",
    "P_LUX.htm": "f5bbaf866c5c08cbb83f4491445b92d4828627c07831e716d19e58613911621b",
    "P_DEMO.xpt": "2e46c6c26bf77cd8989f64011ace12cbf42c0f3e03414eb59acc5328c8f87913",
    "P_DEMO.htm": "6ac8f9b394615b8b53e1de3bc089c51bd8f1004c01efb746e303476c1f918b86",
    "P_DIQ.xpt": "79153f799fc2171792771c4aa250029c62807f14915f1f81405b03233b1e5ae3",
    "P_DIQ.htm": "35db59bda8e3cb5409ee3877096b8cb473481532def2b3df9264b5254508e04a",
    "P_BIOPRO.xpt": "f242cb9f9da5787f77d81ffb02822350e01cea4adf072d23bc96eb008182010c",
    "P_BIOPRO.htm": "ec7c2a15c1a114f907cc61f003b4c1218e625c4cbce2eadfa1e974d3bf4e38b5",
    "P_CBC.xpt": "8a910eacc0fad8d3b817bb01699c5d90761c60be3b2daaaf025396b58de96ef8",
    "P_CBC.htm": "0cf0a110bb752ee3c4c64ec556a40b82e6ead22927c09a25a876bc2d216d94cd",
    "P_GHB.xpt": "dac9e423f56041c2ec46486cb16be16d3347e0a81a575985882ffad5a60e1195",
    "P_GHB.htm": "02029f063fdae928efef2a29f4fefb90b807e3e6d1e1ab1fb02e20a0d07fc84f",
    "P_GLU.xpt": "91b83c46fb4707c431838159135e93693a0572bce54074f5a890f0ee104732b3",
    "P_GLU.htm": "a856f186b25448b7587d81f16f6df0f5cca86fbfe7872885b5e6bec77d3baaa4",
    "P_BMX.xpt": "7038d0da3169420a4a3cbaec09ac586a701b38e1c7b925431b60e13ac24fed66",
    "P_BMX.htm": "4f3736812ce18aec46d2264791d17a5990d5354bf7835dadbefff978809aba78",
    "LUX_L.xpt": "40e49c5f1b58054e4787cd59cdeb224cd7658784b760274c3449bd4c1eb64c34",
    "LUX_L.htm": "93f31c3dc655971d0c3849c69984df87bb71ae4f04b1a959de783585509e61ff",
    "DEMO_L.xpt": "ca4374a158b493b8b0163e1388da21d57a18d1b9cecff2aa4e2fa2bec494fe23",
    "DEMO_L.htm": "d85d99207a3f03345f1f16223537005bc85b9ea3a67e84c8f0543aaf89d43975",
    "DIQ_L.xpt": "9535a023673ae869afae19d842d8679e06f6a464606ac15900686b41ef05090f",
    "DIQ_L.htm": "cfc823723f5e37039b39108a614513d6c1f210f30f885a45d6a4ea07a718896a",
    "BIOPRO_L.xpt": "912b345aad6b71d53a3bc299a7f3bb0d5530e9fa5b6e76d2d00103979861a476",
    "BIOPRO_L.htm": "e0e489726de02a42e52abd23eef959b73f741212257fba2151c9bf20a33c76b7",
    "CBC_L.xpt": "4405da2a5899dcd11e3ef4dbec0b4d2fca6d736a3efa7a85afee668baa95923f",
    "CBC_L.htm": "62fe95a290278d019c472504b0130003061e3851e28cfee7ccbbd4727f6ad413",
    "GHB_L.xpt": "67aee0353160e2392dc0a33bece99b90764a630c76d82415ac4639105ad9dd03",
    "GHB_L.htm": "c65e1cec9596ff6b6db9719278400b82e25f30416653adc54ecf2c5cf96ccd53",
    "GLU_L.xpt": "70f773ab37e3d8485341f32137e280e05b9279e5fe9b6f0362e4052d8fe9a201",
    "GLU_L.htm": "737169f95a63beb8fb4c7f44c596b31f2c6b0229637c1993d1d9ce2c0874c138",
    "BMX_L.xpt": "44440c416d9ad709e8b1708a5975378ab4d5b18edc39eb5015c2ae7186500170",
    "BMX_L.htm": "1d10934773f995bf994cca2f3e1de1e7bd2901f79c519b3faa88c1e3d4eaa18c",
}
LSM_THRESHOLD = 8.0
SPLIT = {"train": 0.8, "dev": 0.2}                            # of the 2017-2020 cohort, per class
# The measurements: every analyte of the laboratory components BIOPRO (standard biochemistry profile), CBC (complete
# blood count), GHB (glycohemoglobin) and GLU (fasting glucose, fasting subsample) and every body measure of BMX that
# exists in both cycles, in conventional units. Left out: the SI-unit duplicates (LBDS*SI) and comment codes of the same
# analytes, BMXRECUM and BMXHEAD (infants only), BMDBMIC (children), status codes, and variables of only one cycle.
# The LUX exam's own outputs are the label's exam and never inputs. The last column is the value a measurement takes
# when it was not made: a typical healthy adult value (no dataset statistic).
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
BASE = ["age", "male", "told_diabetes", "told_borderline_diabetes"]   # never missing in the cohort
FIB4_NFS = ["RIDAGEYR", "LBXSASSI", "LBXSATSI", "LBXPLTSI", "LBXSAL", "BMXBMI"]   # must be recorded (+ DIQ010 1-3)
_LABEL_RE = re.compile(r'<dt>Variable Name: </dt>\s*<dd class="info">([^<]+)</dd>\s*<dt>SAS Label: </dt>\s*'
                       r'<dd>([^<]*)</dd>', re.S)


def features() -> list[str]:
    return BASE + [f for f, _, _, _ in MEASURES] + [f"{f}_missing" for f, _, _, _ in MEASURES]


def _path(cycle: str, comp: str, ext: str) -> Path:
    """One component file (data .xpt or codebook .htm) of one cycle, downloaded once."""
    pre, suf, year = CYCLES[cycle]
    name = f"{pre}{comp}{suf}.{ext}"
    return fetch(URL.format(year=year, file=name), raw("cln", "nhanes", cycle, name), SHA256[name])


def read_xpt(path: Path):
    """An NHANES SAS transport file as released (variable names and numeric codes kept)."""
    import pandas as pd

    df = pd.read_sas(path, format="xport")
    for c in df.columns:  # character variables arrive as bytes
        if df[c].dtype == object:
            df[c] = df[c].map(lambda b: b.decode("latin-1") if isinstance(b, bytes) else b)
    if "SEQN" in df:
        df["SEQN"] = df["SEQN"].astype(np.int64)
    return df


def _codebook(cycle: str, comp: str) -> dict[str, str]:
    """Variable -> SAS label, parsed from the NHANES codebook page."""
    text = _path(cycle, comp, "htm").read_text(encoding="utf-8", errors="replace")
    return {m.group(1).strip(): " ".join(html.unescape(m.group(2)).split()) for m in _LABEL_RE.finditer(text)}


def _complete_exam_text(cycle: str) -> str:
    text = _path(cycle, "LUX", "htm").read_text(encoding="utf-8", errors="replace")
    flat = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())
    m = re.search(r"1 = (Complete exam \(i\.e\., .*?\))\. 2 = Partial", flat)
    assert m, "complete-exam definition not found in the LUX codebook"
    return m.group(1)


def _cycle(cycle: str):
    """LUX rows of one cycle with the input components joined by SEQN; (DataFrame, eligibility steps)."""
    df = read_xpt(_path(cycle, "LUX", "xpt"))
    assert df["SEQN"].is_unique
    for comp in COMPONENTS[1:]:
        c = read_xpt(_path(cycle, comp, "xpt"))
        assert c["SEQN"].is_unique, f"{cycle} {comp}: SEQN not unique"
        dup = [k for k in c.columns if k != "SEQN" and k in df.columns]
        df = df.merge(c.drop(columns=dup), on="SEQN", how="left", validate="one_to_one")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-30, 0.0)   # SAS transport files read zeros as 5.4e-79
    steps = [("LUX rows (participants examined, age 12 or over)", len(df))]
    e = np.array((df["LUAXSTAT"] == 1).to_numpy())   # a writable copy (pandas may return a read-only view)
    steps.append(("complete exam (LUAXSTAT = 1)", int(e.sum())))
    e &= (df["RIDAGEYR"] >= 18).to_numpy()
    steps.append(("aged 18 or over", int(e.sum())))
    for v in FIB4_NFS[:4]:
        e &= df[v].notna().to_numpy()
    steps.append(("age, AST, ALT and platelets recorded (FIB-4 inputs)", int(e.sum())))
    for v in FIB4_NFS[4:]:
        e &= df[v].notna().to_numpy()
    e &= df["DIQ010"].isin([1, 2, 3]).to_numpy()
    steps.append(("albumin and BMI recorded, DIQ010 yes / no / borderline (NFS inputs)", int(e.sum())))
    out = df[e].sort_values("SEQN").reset_index(drop=True)
    assert out["LUXSMED"].notna().all()
    return out, steps


def _matrix(df) -> tuple[np.ndarray, np.ndarray]:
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


def prepare_nhanes_fib4(out: Path) -> dict:
    feats = features()
    frames, steps, labels = {}, {}, {}
    for cycle in CYCLES:
        frames[cycle], steps[cycle] = _cycle(cycle)
        labels[cycle] = {}
        for comp in COMPONENTS:
            labels[cycle].update(_codebook(cycle, comp))
    variables = ["RIDAGEYR", "RIAGENDR", "DIQ010", "LUAXSTAT", "LUXSMED"] + [v for _, v, _, _ in MEASURES]
    for v in variables:
        assert all(v in labels[c] for c in CYCLES), f"{v} is not in both cycles' codebooks"
    exam = {c: _complete_exam_text(c) for c in CYCLES}
    rng = np.random.default_rng(SEED)
    n, missing_counts, cohorts = {}, {}, {}
    tr = frames[TRAIN_CYCLE]
    y_tr = (tr["LUXSMED"] >= LSM_THRESHOLD).to_numpy(np.int64)
    X_tr, miss_tr = _matrix(tr)
    parts = split_sorted(y_tr, SPLIT, rng)
    te = frames[TEST_CYCLE]
    y_te = (te["LUXSMED"] >= LSM_THRESHOLD).to_numpy(np.int64)
    X_te, miss_te = _matrix(te)
    for split, (df, X, y, miss, ii) in {"train": (tr, X_tr, y_tr, miss_tr, parts["train"]),
                                       "dev": (tr, X_tr, y_tr, miss_tr, parts["dev"]),
                                       "test": (te, X_te, y_te, miss_te, np.arange(len(y_te)))}.items():
        save(out, split, X=X[ii].astype(np.float32), y=y[ii],
             seqn=df["SEQN"].to_numpy(np.int64)[ii], lsm=df["LUXSMED"].to_numpy(np.float32)[ii])
        n[split] = {"participants": int(len(ii)), "positive": int(y[ii].sum()),
                    "counts": np.bincount(y[ii], minlength=2).tolist(),
                    "cycle": TRAIN_CYCLE if split != "test" else TEST_CYCLE}
        missing_counts[split] = {f: int(c) for (f, _, _, _), c in zip(MEASURES, miss[ii].sum(axis=0)) if c}
    write_features(out, feats)
    for cycle, df in frames.items():
        y = (df["LUXSMED"] >= LSM_THRESHOLD).to_numpy()
        cohorts[cycle] = {"eligible": int(len(df)), "positive": int(y.sum()), "positive_share": float(y.mean())}
    return {"source": "NHANES 2017-March 2020 pre-pandemic (P_ files) and August 2021-August 2023 (_L files), CDC/NCHS "
                      "(https://wwwn.cdc.gov/nchs/nhanes/)",
            "raw": {f"cln/nhanes/{c}/{CYCLES[c][0]}{comp}{CYCLES[c][1]}.xpt":
                    SHA256[f"{CYCLES[c][0]}{comp}{CYCLES[c][1]}.xpt"] for c in CYCLES for comp in sorted(COMPONENTS)},
            "classes": ["lsm_below_8", "lsm_8_or_more"], "features": feats, "n_features": len(feats),
            "label": f"LUXSMED (median liver stiffness, kPa) >= {LSM_THRESHOLD}", "lsm_threshold_kpa": LSM_THRESHOLD,
            "complete_exam_definition": exam, "eligibility_steps": steps, "cohorts": cohorts,
            "split": {"train_dev": f"{TRAIN_CYCLE}, {SPLIT} within each class, seed {SEED}",
                      "test": f"all of {TEST_CYCLE}"},
            "n": n, "missing_counts": missing_counts,
            "measures": [{"feature": f, "variable": v, "component": c, "value_if_missing": x,
                          "label": labels[TRAIN_CYCLE][v], "label_2021_2023": labels[TEST_CYCLE][v]}
                         for f, v, c, x in MEASURES],
            "base_inputs": {"age": "RIDAGEYR", "male": "RIAGENDR == 1", "told_diabetes": "DIQ010 == 1",
                            "told_borderline_diabetes": "DIQ010 == 3"},
            "base_labels": {v: labels[TRAIN_CYCLE][v] for v in ("RIDAGEYR", "RIAGENDR", "DIQ010")},
            "survey_weights": "not used (participants unweighted)",
            "preprocessing": "conventional units as released; a measurement not made for a participant takes "
                             "value_if_missing and <name>_missing = 1; values with |v| < 1e-30 (SAS transport zeros) "
                             "are 0. No other cleaning.",
            "seed": SEED}


PREPARE = {"CLN-04": prepare_nhanes_fib4}
