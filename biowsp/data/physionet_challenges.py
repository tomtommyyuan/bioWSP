"""PhysioNet / Computing in Cardiology Challenges (open access).

  CLN-02 sepsis         2019 challenge, hospital system A (training set A): every hour of an ICU stay is an item, label
                        = the challenge's SepsisLabel; patients split 40 / 20 / 40, stratified by whether the stay has
                        sepsis. Inputs: the 40 hourly variables (forward-filled within the stay, a normal adult value
                        before the first measurement) and one indicator per variable for "not recorded this hour".
  CLN-03 physionet2012  2012 challenge: in-hospital death after an ICU stay of >= 48 h. The challenge's sets A, B, C are
                        train, dev and test. Inputs: per time series the min, max and last value over the 48 h plus a
                        `_missing` indicator, and the admission descriptors. SAPS-I and SOFA as shipped are kept as
                        extra arrays (never inputs).
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file
from ._splits import SEED, save, write_features

# ================================================================================================ CLN-02 sepsis
SEPSIS_URL = "https://physionet.org/files/challenge-2019/1.0.0/training/training_set{s}/"
SEPSIS_FILES = {"A": (20_336, "42823a8f5bea1d2d9b1b7ded5a24696025855a0d240909a6d92fc06e945a1f60")}  # files, digest
SEPSIS_VARS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2",
               "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose",
               "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT",
               "WBC", "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
# The value a variable takes until its first measurement in the stay: a clinically normal adult value (no dataset
# statistic); demographics without a record get 0.
SEPSIS_NORMAL = {"HR": 80, "O2Sat": 97, "Temp": 37.0, "SBP": 120, "MAP": 85, "DBP": 70, "Resp": 16, "EtCO2": 35,
                 "BaseExcess": 0, "HCO3": 24, "FiO2": 0.21, "pH": 7.40, "PaCO2": 40, "SaO2": 97, "AST": 25, "BUN": 14,
                 "Alkalinephos": 70, "Calcium": 9.3, "Chloride": 102, "Creatinine": 0.9, "Bilirubin_direct": 0.2,
                 "Glucose": 100, "Lactate": 1.0, "Magnesium": 2.0, "Phosphate": 3.5, "Potassium": 4.2,
                 "Bilirubin_total": 0.7, "TroponinI": 0.01, "Hct": 42, "Hgb": 14, "PTT": 30, "WBC": 7.5,
                 "Fibrinogen": 300, "Platelets": 250, "Age": 0, "Gender": 0, "Unit1": 0, "Unit2": 0,
                 "HospAdmTime": 0, "ICULOS": 0}
SEPSIS_SPLIT = {"train": 0.4, "dev": 0.2, "test": 0.4}  # of the patients, stratified by sepsis


def _directory_digest(files: list[Path]) -> str:
    """sha256 over the file names and the sha256 of each file, in name order."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode()); h.update(sha256_file(f).encode())
    return h.hexdigest()


def _fetch_retry(url: str, dest: Path, tries: int = 5) -> Path:
    for k in range(tries):
        try:
            return fetch(url, dest)
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(10)


def sepsis_files(setname: str) -> list[Path]:
    """Download one training set file by file (about 20,000 small files, 8 at a time) and check it as a whole."""
    url, d = SEPSIS_URL.format(s=setname), raw("sepsis", f"training_set{setname}")
    listing = raw("sepsis", f"list_{setname}.txt")
    if not listing.exists():
        listing.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "biowsp"})) as r:
            names = sorted(set(re.findall(r"p\d+\.psv", r.read().decode())))
        listing.write_text("\n".join(names) + "\n")
    names = listing.read_text().split()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda n: _fetch_retry(url + n, d / n), names))
    files = sorted(d.glob("*.psv"))
    n_files, digest = SEPSIS_FILES[setname]
    if len(files) != n_files or _directory_digest(files) != digest:
        raise ValueError(f"{d}: {len(files)} files that differ from the published set ({n_files} files); "
                         "delete the folder and download it again")
    return files


def _sepsis_hospital(files: list[Path]):
    """All stays of one training set: (X hours x 80, y, patient index, ICU hour, patient ids)."""
    import pandas as pd

    Xs, ys, pids, hours, names = [], [], [], [], []
    for k, f in enumerate(files):
        d = pd.read_csv(f, sep="|")
        values = d[SEPSIS_VARS].to_numpy(np.float64)
        missing = np.isnan(values)
        filled = pd.DataFrame(values).ffill().to_numpy()           # forward fill within the stay
        normal = np.array([SEPSIS_NORMAL[v] for v in SEPSIS_VARS], dtype=np.float64)
        filled = np.where(np.isnan(filled), normal, filled)        # before the first measurement: the normal value
        Xs.append(np.hstack([filled, missing.astype(np.float64)]).astype(np.float32))
        ys.append(d["SepsisLabel"].to_numpy(np.int64))
        pids.append(np.full(len(d), k, dtype=np.int64))
        hours.append(d["ICULOS"].to_numpy(np.int64))
        names.append(f.stem)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(pids), np.concatenate(hours), names


def prepare_sepsis(out: Path, setname: str = "A") -> dict:
    files = sepsis_files(setname)
    X, y, pid, hour, names = _sepsis_hospital(files)
    septic = np.zeros(pid.max() + 1, dtype=np.int64)
    np.maximum.at(septic, pid, y)
    rng = np.random.default_rng(SEED)
    pp = {s: [] for s in SEPSIS_SPLIT}
    for c in (0, 1):
        ids = rng.permutation(np.flatnonzero(septic == c))
        n_tr, n_dv = int(round(SEPSIS_SPLIT["train"] * len(ids))), int(round(SEPSIS_SPLIT["dev"] * len(ids)))
        for s, ii in (("train", ids[:n_tr]), ("dev", ids[n_tr:n_tr + n_dv]), ("test", ids[n_tr + n_dv:])):
            pp[s].append(ii)
    n = {}
    for s, parts in pp.items():
        keep = np.isin(pid, np.concatenate(parts))
        save(out, s, X=X[keep], y=y[keep], pid=pid[keep], hour=hour[keep])
        n[s] = {"patients": int(sum(len(p) for p in parts)), "septic_patients": int(len(parts[1])),
                "hours": int(keep.sum()), "positive_hours": int(y[keep].sum())}
    feats = SEPSIS_VARS + [f"{v}_missing" for v in SEPSIS_VARS]
    write_features(out, feats)
    miss = (X[:, 40:] > 0).mean(axis=0)
    return {"source": "PhysioNet/Computing in Cardiology Challenge 2019, training set " + setname,
            "raw": {"directory": f"sepsis/training_set{setname}", "n_files": len(files),
                    "sha256_of_names_and_file_sha256s": SEPSIS_FILES[setname][1],
                    "url": SEPSIS_URL.format(s=setname)},
            "classes": ["no_sepsis", "sepsis"], "features": feats, "normal_values": SEPSIS_NORMAL,
            "missing_share_per_variable": dict(zip(SEPSIS_VARS, np.round(miss, 4).tolist())),
            "n": n, "split": SEPSIS_SPLIT, "n_patients": len(names), "septic_patients": int(septic.sum()),
            "positive_hour_share": float(y.mean()),
            "preprocessing": "per stay: forward fill, then the normal value before a variable's first measurement; "
                             "plus one indicator per variable, 1 if it was not recorded in that hour",
            "seed": SEED}


# ================================================================================================ CLN-03 physionet2012
PN12_URL = "https://physionet.org/files/challenge-2012/1.0.0/"
PN12_RAW = {  # file: sha256
    "set-a.tar.gz": "8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920",
    "set-b.tar.gz": "b1637a2a423a8e76f8f087896cfc5fdf28f88519e1f4e874fbda69b2a64dac30",
    "set-c.tar.gz": "a4a56b95bcee4d50a3874fe298bf2998f2ed0dd98a676579573dc10419329ee1",
    "Outcomes-a.txt": "2613ea60ccda29f87571a7d6b09ad130858a8ccd66325bd073365925026883c2",
    "Outcomes-b.txt": "1305f29734da374a809483229a99f33a9230aa8d4fa74b1a2d6ad788136423d5",
    "Outcomes-c.txt": "0b32dcb7753c0f18f2f5fde498a28618b8879c5e527ce0dae8ad120dd7e205c9",
}
DESCRIPTORS = ["RecordID", "Age", "Gender", "Height", "ICUType", "Weight"]
OUTCOME_COLS = ["RecordID", "SAPS-I", "SOFA", "Length_of_stay", "Survival", "In-hospital_death"]
# The 37 time series in the order of the challenge page, with the names the files use. Units are the page's, except
# Mg: the page says mmol/L, but the values are on the mg/dL scale (median 2.0, interquartile range 1.8-2.2 in set A).
PN12_SERIES = [  # (name in the files, meaning, unit as in the data)
    ("Albumin", "albumin", "g/dL"), ("ALP", "alkaline phosphatase", "IU/L"), ("ALT", "alanine transaminase", "IU/L"),
    ("AST", "aspartate transaminase", "IU/L"), ("Bilirubin", "bilirubin", "mg/dL"),
    ("BUN", "blood urea nitrogen", "mg/dL"), ("Cholesterol", "cholesterol", "mg/dL"),
    ("Creatinine", "serum creatinine", "mg/dL"),
    ("DiasABP", "invasive diastolic arterial blood pressure", "mmHg"),
    ("FiO2", "fractional inspired O2", "fraction, 0.21 = room air"), ("GCS", "Glasgow Coma Score", "3 to 15"),
    ("Glucose", "serum glucose", "mg/dL"), ("HCO3", "serum bicarbonate", "mmol/L"), ("HCT", "hematocrit", "%"),
    ("HR", "heart rate", "beats per minute"), ("K", "serum potassium", "mEq/L"), ("Lactate", "lactate", "mmol/L"),
    ("Mg", "serum magnesium", "mg/dL"), ("MAP", "invasive mean arterial blood pressure", "mmHg"),
    ("MechVent", "mechanical ventilation", "1 = yes (the files contain only the value 1)"),
    ("Na", "serum sodium", "mEq/L"), ("NIDiasABP", "non-invasive diastolic arterial blood pressure", "mmHg"),
    ("NIMAP", "non-invasive mean arterial blood pressure", "mmHg"),
    ("NISysABP", "non-invasive systolic arterial blood pressure", "mmHg"),
    ("PaCO2", "partial pressure of arterial CO2", "mmHg"), ("PaO2", "partial pressure of arterial O2", "mmHg"),
    ("pH", "arterial pH", ""), ("Platelets", "platelet count", "cells/nL (= 10^3 per uL)"),
    ("RespRate", "respiration rate", "breaths per minute"), ("SaO2", "O2 saturation in hemoglobin", "%"),
    ("SysABP", "invasive systolic arterial blood pressure", "mmHg"), ("Temp", "temperature", "deg C"),
    ("TroponinI", "troponin-I", "ug/L"), ("TroponinT", "troponin-T", "ug/L"),
    ("Urine", "urine output, per charted entry", "mL"), ("WBC", "white blood cell count", "cells/nL (= 10^3 per uL)"),
    ("Weight", "weight, as a time series (often measured hourly, for estimating fluid balance)", "kg"),
]
PN12_VARS = [v for v, _, _ in PN12_SERIES]
# The value of a variable never recorded in the 48 h: a clinically normal adult value (no dataset statistic), the same
# as the sepsis task's where the variable is shared. MechVent is recorded only as 1, so "never recorded" is 0.
PN12_NORMAL = {"Albumin": 4.0, "ALP": 70, "ALT": 25, "AST": 25, "Bilirubin": 0.7, "BUN": 14, "Cholesterol": 180,
               "Creatinine": 0.9, "DiasABP": 70, "FiO2": 0.21, "GCS": 15, "Glucose": 100, "HCO3": 24, "HCT": 42,
               "HR": 80, "K": 4.2, "Lactate": 1.0, "Mg": 2.0, "MAP": 85, "MechVent": 0, "Na": 140, "NIDiasABP": 70,
               "NIMAP": 85, "NISysABP": 120, "PaCO2": 40, "PaO2": 95, "pH": 7.40, "Platelets": 250, "RespRate": 16,
               "SaO2": 97, "SysABP": 120, "Temp": 37.0, "TroponinI": 0.01, "TroponinT": 0.01, "Urine": 60, "WBC": 7.5,
               "Weight": 80}
# Admission descriptors that can be -1 (missing): the value they then take (Gender: halfway between the two codes).
PN12_DESC_NORMAL = {"Gender": 0.5, "Height": 170, "AdmissionWeight": 80}
PN12_ICU = [(1, "ICUType_CCU", "coronary care unit"), (2, "ICUType_CSRU", "cardiac surgery recovery unit"),
            (3, "ICUType_MICU", "medical ICU"), (4, "ICUType_SICU", "surgical ICU")]
PN12_DESC = (["Age", "Gender", "Height", "AdmissionWeight", "Gender_missing", "Height_missing",
              "AdmissionWeight_missing"] + [n for _, n, _ in PN12_ICU])
PN12_STATS = ("min", "max", "last")
PN12_SETS = {"train": "a", "dev": "b", "test": "c"}


def pn12_features() -> list[str]:
    return PN12_DESC + [f"{v}_{s}" for v in PN12_VARS for s in PN12_STATS] + [f"{v}_missing" for v in PN12_VARS]


def _pn12_read_set(tar_path: Path, set_name: str):
    """Parse every <RecordID>.txt in one set's tarball (read in place). The six descriptors are the rows at 00:00 named
    RecordID, Age, Gender, Height, ICUType and the first Weight at 00:00 in file order (in some records they are
    interleaved with observations made at 00:00); every other row, including later Weight rows, is a time-series
    observation (set, RecordID, minutes since admission, Parameter, Value)."""
    desc, ts = [], []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.rsplit("/", 1)[-1]
            if not re.fullmatch(r"\d+\.txt", name):
                continue
            rows = list(csv.reader(io.StringIO(tf.extractfile(m).read().decode("ascii"))))
            body = [r for r in rows[1:] if r]
            d, rest = {"set": set_name, "file": name}, []
            for t, p, v in body:
                if t == "00:00" and p in DESCRIPTORS and p not in d:
                    d[p] = float(v)
                else:
                    rest.append((t, p, v))
            desc.append(d)
            rid = int(name[:-4])
            for t, p, v in rest:
                hh, mm = t.split(":")
                ts.append((set_name, rid, int(hh) * 60 + int(mm), p, float(v)))
    return desc, ts


def pn12_tables():
    """(descriptors, time series, outcomes) of all three sets, as the challenge ships them."""
    import pandas as pd

    paths = {f: fetch(PN12_URL + f, raw("cln", "physionet2012", f), sha) for f, sha in PN12_RAW.items()}
    all_desc, all_ts, all_out = [], [], []
    for s in "abc":
        desc, ts = _pn12_read_set(paths[f"set-{s}.tar.gz"], s)
        o = pd.read_csv(paths[f"Outcomes-{s}.txt"])
        assert list(o.columns) == OUTCOME_COLS, list(o.columns)
        o.insert(0, "set", s)
        all_desc += desc
        all_ts += ts
        all_out.append(o)
    desc = pd.DataFrame(all_desc)
    desc["RecordID"] = desc["RecordID"].astype(np.int64)
    ts = pd.DataFrame(all_ts, columns=["set", "RecordID", "minutes", "Parameter", "Value"])
    return desc.drop(columns=["file"]), ts, pd.concat(all_out, ignore_index=True)


def prepare_physionet2012(out: Path) -> dict:
    """All 12,000 stays; the challenge's sets are the splits. Per stay and time series: min, max and last value over
    the 48 h (last = the latest time stamp; among equal time stamps the last row in the record file), or the normal
    value and `_missing` = 1 if never recorded. Dropped before that: set C's rows without a variable name (an
    unlabelled, partly shifted copy of the Albumin feed) and every negative value (the challenge page: -1 indicates
    missing or unknown data)."""
    descriptors, ts, outcomes = pn12_tables()
    de = descriptors.set_index("RecordID").sort_index()
    oc = outcomes.set_index("RecordID").sort_index()
    assert len(de) == len(oc) == 12_000 and de.index.equals(oc.index), "descriptors / outcomes do not match"
    assert (de["set"] == oc["set"]).all()

    unnamed = (ts["Parameter"] == "").to_numpy()
    assert set(ts.loc[unnamed, "set"]) == {"c"}, "rows without a variable name outside set C"
    ts = ts[~unnamed]
    assert set(ts["Parameter"]) == set(PN12_VARS), sorted(set(ts["Parameter"]) ^ set(PN12_VARS))
    neg = (ts["Value"] < 0).to_numpy()
    negative_dropped = {k: int(v) for k, v in ts[neg].groupby("Parameter").size().items()}
    ts = ts[~neg]
    ts = ts.assign(row=np.arange(len(ts))).sort_values(["RecordID", "Parameter", "minutes", "row"], kind="stable")
    assert ts["minutes"].between(0, 48 * 60).all()
    g = ts.groupby(["RecordID", "Parameter"], sort=True)["Value"]
    agg = {"min": g.min(), "max": g.max(), "last": g.last()}
    rec = de.index.to_numpy()
    wide = {s: agg[s].unstack("Parameter").reindex(index=rec, columns=PN12_VARS) for s in PN12_STATS}
    recorded = wide["min"].notna().to_numpy()

    cols = []
    for k, v in enumerate(PN12_VARS):
        for s in PN12_STATS:
            col = wide[s][v].to_numpy(np.float64)
            cols.append(np.where(recorded[:, k], col, float(PN12_NORMAL[v])))
    series = np.stack(cols, axis=1)
    indicators = (~recorded).astype(np.float64)

    age = de["Age"].to_numpy(np.float64)
    icu = de["ICUType"].to_numpy(np.float64)
    assert (age >= 0).all() and np.isin(icu, [1, 2, 3, 4]).all()
    desc_vals, desc_miss = [], []
    for name, column in (("Gender", "Gender"), ("Height", "Height"), ("AdmissionWeight", "Weight")):
        v = de[column].to_numpy(np.float64)
        assert ((v >= 0) | (v == -1)).all(), f"{column}: negative values other than -1"
        miss = v < 0
        desc_vals.append(np.where(miss, float(PN12_DESC_NORMAL[name]), v))
        desc_miss.append(miss.astype(np.float64))
    assert set(np.unique(desc_vals[0])) <= {0.0, 0.5, 1.0}
    onehot = [(icu == code).astype(np.float64) for code, _, _ in PN12_ICU]
    X = np.column_stack([age] + desc_vals + desc_miss + onehot + [series, indicators])
    feats = pn12_features()
    assert X.shape == (12_000, len(feats)) and np.isfinite(X).all()
    X = X.astype(np.float32)

    y = oc["In-hospital_death"].to_numpy(np.int64)
    saps1, sofa = oc["SAPS-I"].to_numpy(np.int64), oc["SOFA"].to_numpy(np.int64)
    assert set(np.unique(y)) == {0, 1}
    sets = de["set"].to_numpy()
    n, coverage, scores_missing = {}, {}, {}
    for split, s in PN12_SETS.items():
        keep = sets == s
        assert keep.sum() == 4000
        save(out, split, X=X[keep], y=y[keep], record_id=rec[keep].astype(np.int64), saps1=saps1[keep],
             sofa=sofa[keep])
        n[split] = {"set": s.upper(), "stays": int(keep.sum()), "deaths": int(y[keep].sum()),
                    "counts": np.bincount(y[keep], minlength=2).tolist()}
        coverage[split] = dict(zip(PN12_VARS, np.round(recorded[keep].mean(axis=0), 4).tolist()))
        scores_missing[split] = {"saps1": int((saps1[keep] < 0).sum()), "sofa": int((sofa[keep] < 0).sum())}
    write_features(out, feats)
    return {"source": "PhysioNet/Computing in Cardiology Challenge 2012, v1.0.0 "
                      "(https://physionet.org/content/challenge-2012/1.0.0/)",
            "raw": {f"cln/physionet2012/{f}": sha for f, sha in sorted(PN12_RAW.items())},
            "classes": ["survivor", "in_hospital_death"], "features": feats, "n_features": len(feats),
            "label": "In-hospital_death of Outcomes-{a,b,c}.txt (0 survivor, 1 died in hospital)",
            "split": {s: f"challenge set {v.upper()}" for s, v in PN12_SETS.items()}, "n": n,
            "n_stays": int(len(y)), "deaths": int(y.sum()), "death_share": float(y.mean()),
            "normal_values": PN12_NORMAL, "descriptor_missing_values": PN12_DESC_NORMAL,
            "descriptor_missing_counts": {nm: int(m.sum()) for nm, m in
                                          zip(("Gender", "Height", "AdmissionWeight"), desc_miss)},
            "unnamed_rows_dropped_set_c": int(unnamed.sum()), "negative_values_dropped": negative_dropped,
            "coverage_share_recorded": coverage, "shipped_scores_missing": scores_missing,
            "extra_arrays": {"record_id": "RecordID", "saps1": "SAPS-I as shipped (-1 = not computed)",
                             "sofa": "SOFA as shipped (-1 = not computed)"},
            "never_inputs": ["Length_of_stay", "Survival", "SAPS-I", "SOFA"],
            "preprocessing": "per stay and time series over 0-48 h: min, max, last (latest time stamp; ties: last row "
                             "in the record); never recorded: the normal value and <name>_missing = 1. Dropped first: "
                             "rows without a variable name (set C) and negative values (-1 = missing per the "
                             "challenge). Descriptors: -1 -> the value in descriptor_missing_values and "
                             "<name>_missing = 1; ICUType one-hot. No other cleaning (outliers stay).",
            "seed": None}


PREPARE = {"CLN-02": prepare_sepsis, "CLN-03": prepare_physionet2012}
