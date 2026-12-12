"""CLN-10: death from any cause within five years of a breast-cancer diagnosis (METABRIC, cBioPortal datahub).

Source: the `brca_metabric` study of the cBioPortal datahub (pinned commit): patient and sample clinical tables and
the Illumina HT-12 v3 expression matrix (the publisher's log2 intensities; 689 MB).

One item is one person with a primary tumour, expression and a known five-year label: 1 if they died within 60
months, 0 if followed for at least 60 months; anyone censored earlier is excluded. Inputs: age, tumour size,
positive nodes, grade, ER / PR / HER2 status and fifteen expression values (BIRC5, measured by two probes, is the
median of both). Split: a fixed hash of the person id. Encoded with training medians, missingness indicators and
z-scores.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._clinical import csv_roundtrip, encode_table, person_split
from ._tables import read_csv, to_numeric, write_splits

URL = ("https://media.githubusercontent.com/media/cBioPortal/datahub/86690e1ed9752b1dcd50b5657f5f05eafa4b6b78/"
       "public/brca_metabric/")
FILES = {"data_clinical_patient.txt": "2a6bbadc6e4b2b07c0505559d438da959fc5c9aba55c7194abc394e2d6454995",
         "data_clinical_sample.txt": "9a2291e065e2a0a5337b4eaeb09836e70b1bc3e1ed17714a013b53515697e6dc",
         "data_mrna_illumina_microarray.txt": "4470069455a4ed38ffed5d12513e468bbf5b9a57d66fa1162e7bd9a64889ab7a"}
PANEL = ["ERBB2", "ESR1", "PGR", "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "BCL2", "SCUBE2", "BAG1", "MMP11",
         "CD68", "GSTM1", "GRB7"]
CLINICAL = ["age_years", "tumor_size_mm", "positive_nodes", "histologic_grade", "er_positive", "pr_positive",
            "her2_positive"]
INPUTS = CLINICAL + ["expr_" + g for g in PANEL]
CLASSES = ["alive_at_5y", "died_within_5y"]


def survival_label(months, status):
    """1 died within 60 months, 0 followed for 60 months or more, None otherwise (unknown)."""
    try:
        t = float(months)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(t) or t < 0 or status not in ("0:LIVING", "1:DECEASED"):
        return None
    if status == "1:DECEASED" and t <= 60:
        return 1
    return 0 if t >= 60 else None


def expression(path: Path) -> pd.DataFrame:
    """SAMPLE_ID and one column per panel gene (the within-sample median over that gene's rows)."""
    found = defaultdict(list)
    with open(path) as f:
        rows = csv.reader(f, delimiter="\t")
        header = next(rows)
        if header[:2] != ["Hugo_Symbol", "Entrez_Gene_Id"] or len(set(header)) != len(header):
            raise ValueError("expression header invalid")
        for row in rows:
            if len(row) != len(header):
                raise ValueError("expression row width mismatch")
            if row[0] in PANEL:
                found[row[0]].append(to_numeric(row[2:], errors="coerce"))
    if set(found) != set(PANEL):
        raise ValueError("missing named expression genes")
    found = {k: np.median(np.stack(v), axis=0) for k, v in found.items()}
    return pd.DataFrame(found, index=header[2:]).rename_axis("SAMPLE_ID").reset_index()


def table(folder: Path) -> pd.DataFrame:
    """One row per eligible person: row_id, unit, group, target, split, inputs and the source cohort."""
    p = read_csv(folder / "data_clinical_patient.txt", sep="\t", comment="#")
    s = read_csv(folder / "data_clinical_sample.txt", sep="\t", comment="#")
    if not p.PATIENT_ID.is_unique or not s.SAMPLE_ID.is_unique:
        raise ValueError("duplicate clinical keys")
    p["target"] = [survival_label(t, z) for t, z in zip(p.OS_MONTHS, p.OS_STATUS)]
    e = expression(folder / "data_mrna_illumina_microarray.txt")
    x = s.merge(p, on="PATIENT_ID", validate="many_to_one").merge(e, on="SAMPLE_ID", validate="one_to_one")
    eligible = x.target.notna() & x.SAMPLE_TYPE.eq("Primary")
    panel_ok = np.isfinite(x[PANEL].to_numpy()).all(axis=1)
    z = x.loc[eligible & panel_ok].copy()
    f = pd.DataFrame({"row_id": "metabric:" + z.SAMPLE_ID, "unit": "metabric:" + z.PATIENT_ID,
                      "group": "metabric:" + z.PATIENT_ID, "target": z.target.astype(int)})
    f["split"] = [person_split(u) for u in f.unit]
    f["age_years"] = pd.to_numeric(z.AGE_AT_DIAGNOSIS, errors="coerce")
    for a, b in [("TUMOR_SIZE", "tumor_size_mm"), ("LYMPH_NODES_EXAMINED_POSITIVE", "positive_nodes"),
                 ("GRADE", "histologic_grade")]:
        f[b] = pd.to_numeric(z[a], errors="coerce")
    for a, b in [("ER_STATUS", "er_positive"), ("PR_STATUS", "pr_positive"), ("HER2_STATUS", "her2_positive")]:
        f[b] = z[a].map({"Positive": 1., "Negative": 0.})
    for gene in PANEL:
        f["expr_" + gene] = z[gene]
    f["source_cohort"] = z.COHORT
    return f


def prepare_cln10(out: Path) -> dict:
    folder = raw("metabric")
    for name, sha in FILES.items():
        fetch(URL + name, folder / name, sha)
    frame = csv_roundtrip(table(folder))
    frame["target"] = pd.to_numeric(frame.target, errors="raise")
    parts, names = encode_table(frame, INPUTS, regression=False)
    return {"unit": "person"} | write_splits(out, parts, names, classes=CLASSES)


PREPARE = {"CLN-10": prepare_cln10}
