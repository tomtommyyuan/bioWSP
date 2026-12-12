"""MET-07, MET-09, MET-10: disease status from deposited metabolite profiles.

- MET-07 cancer-associated muscle wasting from a urine NMR profile (the MetaboAnalyst "human cachexia" example
  table: 77 patients, 63 metabolite concentrations; Eisner et al. 2011); split by a hash of the patient. The task
  card, as the paper's agents read it, calls the profile "serum".
- MET-09 early gastric cancer against benign gastric disease from a 12-metabolite targeted serum panel (Nature
  Communications 2026 source data and the authors' GitHub tables); the modelling cohort is split 80/20 into train
  and dev by a hash of the participant, and the external validation cohort is the test split.
- MET-10 colorectal cancer against controls and advanced adenomas from a faecal lipid profile (Metabolomics
  Workbench ST003798); split 50/25/25 by a hash of the participant, with per-group quotas.

Every input is log1p-transformed, columns with no finite training value are dropped, and the rest are imputed with
the training median and z-scored with training statistics.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._unit_splits import encode_parts, numeric, require, split_groups, unique
from ._tables import read_csv, write_splits

GITHUB = "https://raw.githubusercontent.com/liyibai123/GC_Metabolomics/3d3264e8f0e0c0ae47c859345baac940e915922d/data/"
SOURCES = {
    "cachexia.csv": ("https://rest.xialab.ca/api/download/metaboanalyst/human_cachexia.csv",
                     "cd3e1d8be8e22e9f8671b2ba15e2f73801d1f21f1b15e671b990dd8b8a369b23"),
    "data_model_group.txt": (GITHUB + "model_group.txt",
                             "2450aff5a81948c05c4c1c0d6c83d4ae31aedd87e8b2b755af0c6d05ae4fcd3d"),
    "data_vali_group.txt": (GITHUB + "vali_group.txt",
                            "fb14fdb8558d6aad70968133896acad581ff9157651b0f3c9d1f567620c47dfd"),
    "data_model_data_origin.txt": (GITHUB + "model_data_origin.txt",
                                   "2266a332176b6f1cbd43c2ecf32945f7c4847cb9ffb76854312d9bbc6fc09680"),
    "data_validation_targeted_data.txt": (GITHUB + "validation_targeted_data.txt",
                                          "4249ceae8678bc23a68f4b1ca17fa3669b3c16471c7ba2a786e9b02bf163b7e2"),
    "gastric_source.xlsx": ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-72983-8/"
                            "MediaObjects/41467_2026_72983_MOESM6_ESM.xlsx",
                            "1ab12c384c6f25c3ecec5e81e76b80df9aa084c1899b66b8eddc300628692367"),
    "crc_ST003798_mwtab.txt": ("https://www.metabolomicsworkbench.org/rest/study/study_id/ST003798/mwtab",
                               "d9ef1cef9dc14036ec0979ee0110299c189577ce71504381100c78e9f7b4f5a1"),
}


def _get(*names) -> Path:
    folder = raw("metabolomics")
    for name in names:
        url, sha = SOURCES[name]
        fetch(url, folder / name, sha)
    return folder


def cachexia(folder: Path):
    """(ids, y, groups, split, names, X) of MET-07."""
    d = read_csv(folder / "cachexia.csv", keep_default_na=False)
    ids = unique(d["Patient ID"], "cachexia patient")
    require(set(d["Muscle loss"]) == {"cachexic", "control"}, "unexpected cachexia class")
    return (ids, d["Muscle loss"].eq("cachexic").to_numpy(int), ids, split_groups(ids, task="MET-07"),
            unique(d.columns[2:], "metabolites"), numeric(d.iloc[:, 2:]))


def gastric(folder: Path):
    """(ids, y, groups, split, names, X) of MET-09: EGC (1) and BGD (0) participants of both cohorts."""
    import openpyxl
    import pandas as pd

    w = openpyxl.load_workbook(folder / "gastric_source.xlsx", read_only=True, data_only=True)
    names = dict((r[0], r[1]) for r in w["Fig.4a"].iter_rows(min_row=4, max_row=15, values_only=True))
    w.close()
    require(len(names) == 12 and all(names.values()), "invalid code/name map")
    frames = []
    for cohort, datafile, labelfile in [("model", "data_model_data_origin.txt", "data_model_group.txt"),
                                        ("external", "data_validation_targeted_data.txt", "data_vali_group.txt")]:
        x = read_csv(folder / datafile, sep="\t")
        y = read_csv(folder / labelfile, sep="\t")
        unique(x.Index, "matrix IDs")
        unique(y.Index, "label IDs")
        require(set(x.Index) == set(y.Index), "matrix/label ID mismatch")
        if cohort == "external":
            require(set(x.columns[1:]) == set(names), "changed external common panel")
        d = x.merge(y, on="Index", validate="one_to_one")
        d = d[d.Group2.isin(["EGC", "BGD"])].copy()
        d["cohort"] = cohort
        frames.append(d)
    z = pd.concat(frames, ignore_index=True)
    ids = unique(z.Index, "combined gastric patient")
    model = z.cohort.eq("model").to_numpy()
    split = np.full(len(z), "test", dtype="<U5")
    split[model] = split_groups(z.loc[model, "Index"], (.8, .2, 0), task="MET-09")
    codes = sorted(names)
    a = numeric(z[codes])
    require(np.isfinite(a).all() and (a >= 0).all(), "invalid targeted concentration")
    return ids, z.Group2.eq("EGC").to_numpy(int), ids, split, [names[c] for c in codes], a


def stool_lipids(folder: Path):
    """(ids, y, groups, split, names, X) of MET-10: CRC (1) against CTRL and AA (0)."""
    import pandas as pd

    root = json.loads((folder / "crc_ST003798_mwtab.txt").read_text())
    require(len(root) == 1, "multiple analyses")
    d = root[0]
    factors = d["SUBJECT_SAMPLE_FACTORS"]
    ids = unique([r["Sample ID"] for r in factors], "CRC sample")
    groups = unique([r["Subject ID"] for r in factors], "CRC subject")
    labs = [r["Factors"]["Group"] for r in factors]
    require(set(labs) == {"CRC", "CTRL", "AA"}, "unexpected CRC class")
    m = pd.DataFrame(d["MS_METABOLITE_DATA"]["Data"])
    require(set(m.columns[1:]) == set(ids), "CRC feature/metadata samples mismatch")
    names = unique(m.Metabolite, "CRC feature")
    a = numeric(m[ids].T)
    require((a[np.isfinite(a)] >= 0).all(), "negative normalized abundance")
    return (ids, np.array([v == "CRC" for v in labs], int), groups,
            split_groups(groups, (.5, .25, .25), task="MET-10", strata=labs), names, a)


def _prepare(out: Path, loaded, classes) -> dict:
    ids, y, groups, split, names, X = loaded
    parts, kept = encode_parts(X, y, ids, groups, split, names, log_nonnegative=True)
    return write_splits(out, parts, kept, classes=classes)


def prepare_met07(out: Path) -> dict:
    return _prepare(out, cachexia(_get("cachexia.csv")), ["not_wasting", "wasting"])


def prepare_met09(out: Path) -> dict:
    folder = _get("data_model_group.txt", "data_vali_group.txt", "data_model_data_origin.txt",
                  "data_validation_targeted_data.txt", "gastric_source.xlsx")
    return _prepare(out, gastric(folder), ["other", "early_gastric_cancer"])


def prepare_met10(out: Path) -> dict:
    return _prepare(out, stool_lipids(_get("crc_ST003798_mwtab.txt")), ["ctrl_or_aa", "crc"])


PREPARE = {"MET-07": prepare_met07, "MET-09": prepare_met09, "MET-10": prepare_met10}
