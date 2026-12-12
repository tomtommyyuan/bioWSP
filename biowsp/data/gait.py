"""GAI-01: Parkinson's disease against control from the vertical ground-reaction force of one usual-paced walk.

Source: "Gait in Parkinson's Disease" (PhysioNet gaitpdb v1.0.0, ODC-By 1.0): demographics and, per subject, 100 Hz
recordings of 8 force sensors under each foot plus the two foot totals.

One item is one subject's first usual-walk recording (`<ID>_01.txt`). Two byte-identical recordings filed under
opposite labels are both removed. Units: a subject id, except that ids whose demographics agree exactly across two
studies, or whose recordings are byte-identical, are joined into one unit; the split is a hash rank of the units.
Inputs per foot (after trimming 5 s at each end): stride time mean and coefficient of variation, stance fraction,
and load-normalised mean / 95th percentile / interquartile force, plus stride-time and stance asymmetry. Features
are imputed and z-scored with training statistics.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._unit_splits import Union, checksums, encode_parts, fetch_many, require, split_groups, unique
from ._tables import to_numeric, write_splits

URL = "https://physionet.org/files/gaitpdb/1.0.0/"
REGISTRY = {"demographics.txt": "ebe5e3c5c3055023b876225d3eb067a9351693e28ce47fa678872ead8284f643",
            "SHA256SUMS.txt": "44903ce52d5428ba218a9cdfd60d5646ab6674df4926233c756ae7c3c7cd50ec"}
CLASSES = ["control", "parkinsons"]


def demographics(path: Path) -> pd.DataFrame:
    """The demographics table; the source has inconsistent trailing tabs, never nonblank extra fields."""
    with path.open() as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    require(rows[0][:2] == ["ID", "Study"], "changed gait metadata header")
    header, body = rows[0][:20], []
    for r in rows[1:]:
        if not any(v.strip() for v in r):
            continue
        require(len(r) >= 20 and not any(v.strip() for v in r[20:]), "unexpected gait trailing field")
        body.append(r[:20])
    d = pd.DataFrame(body, columns=header)
    unique(d.ID, "gait registry ID")
    return d


def duplicate_recordings(files, sums, labels):
    """Groups of ids whose recordings are byte-identical, and those of them that carry different labels."""
    hashes = defaultdict(list)
    for identity, filename in files.items():
        hashes[sums[filename]].append(identity)
    exact = [sorted(v) for v in hashes.values() if len(v) > 1]
    conflicting = [v for v in exact if len({labels[i] for i in v}) > 1]
    return exact, conflicting


def registry(folder: Path):
    """(ids, labels, unit ids, split, {id: usual-walk file}, checksums) of the eligible subjects."""
    d = demographics(folder / "demographics.txt")
    sums = checksums(folder / "SHA256SUMS.txt")
    files = sorted(n for n in sums if re.fullmatch(r"(Ga|Ju|Si)(Pt|Co)\d+_\d+\.txt", n))
    normal = {Path(n).stem.rsplit("_", 1)[0]: n for n in files if n.endswith("_01.txt")}
    require(set(normal) <= set(d.ID), "signal ID absent from demographics")
    u = Union(d.ID)
    cols = ["Gender", "Age", "Height", "Weight", "TUAG"]
    z = pd.DataFrame({c: to_numeric(d[c].tolist(), errors="coerce") for c in cols}, index=d.index)
    z.Height = z.Height.where(z.Height < 3, z.Height / 100)          # cm -> m where recorded in cm
    z["ID"], z["Study"] = d.ID, d.Study
    for _, q in z.dropna().groupby(cols):
        if len(q) > 1 and q.Study.nunique() > 1:                    # identical demographics in two studies
            ids = sorted(q.ID)
            for i in ids[1:]:
                u.merge(ids[0], i)
    exact, conflicting = duplicate_recordings(normal, sums, d.set_index("ID").Group.to_dict())
    quarantine = {i for component in conflicting for i in component}
    for ids in exact:
        if any(i in quarantine for i in ids):
            continue
        for i in ids[1:]:
            u.merge(ids[0], i)
    e = d.loc[d.ID.isin(normal) & ~d.ID.isin(quarantine)].copy()
    require(set(e.Group) == {"1", "2"}, "unexpected gait group")
    require(all(("Pt" in i) == (g == "1") for i, g in zip(e.ID, e.Group, strict=True)),
            "filename/clinical group mismatch")
    ids = e.ID.tolist()
    groups = [u.find(i) for i in ids]
    return ids, e.Group.eq("1").to_numpy(int), groups, split_groups(groups, task="GAI-01"), normal, sums


def walk_features(path: Path) -> dict:
    """Stride, stance and normalised-force summaries of one recording (time, 16 sensors, two foot totals)."""
    a = np.loadtxt(path)
    require(a.ndim == 2 and a.shape[1] == 19 and len(a) >= 3000 and np.isfinite(a).all(), "invalid gait matrix")
    t = a[:, 0]
    dt = np.diff(t)
    require((dt > 0).all() and .009 <= np.median(dt) <= .011 and dt.max() < .02, "invalid gait clock")
    require(np.allclose(a[:, 1:9].sum(1), a[:, 17], atol=.05, rtol=0) and
            np.allclose(a[:, 9:17].sum(1), a[:, 18], atol=.05, rtol=0), "foot total/channel mismatch")
    require((a[:, 1:] >= -1e-6).all(), "negative force")
    a = a[(t >= t[0] + 5) & (t <= t[-1] - 5)]
    t, force = a[:, 0], a[:, 17:19]
    load = np.mean(force.sum(axis=1))
    require(load > 20, "invalid total force")
    out = {}
    for j, name in enumerate(("left", "right")):
        contact = force[:, j] > max(20, .05 * load)
        # Remove isolated <50 ms contact/noncontact runs before stride timing.
        for _ in range(2):
            edges = np.r_[0, np.where(np.diff(contact))[0] + 1, len(contact)]
            for k in range(1, len(edges) - 2):
                lo, hi = edges[k], edges[k + 1]
                if t[hi - 1] - t[lo] < .05:
                    contact[lo:hi] = contact[lo - 1]
        rises = np.where(np.diff(contact.astype(int)) == 1)[0] + 1
        strides = np.diff(t[rises])
        valid = strides[(strides >= .4) & (strides <= 2.5)]
        require(len(valid) >= 10 and len(valid) >= .8 * len(strides), "insufficient physiologic strides")
        out[name + "_stride_mean_s"] = np.mean(valid)
        out[name + "_stride_cv"] = np.std(valid) / np.mean(valid)
        out[name + "_stance_fraction"] = np.mean(contact)
        out[name + "_normalized_mean_load"] = np.mean(force[:, j]) / load
        out[name + "_normalized_force_p95"] = np.quantile(force[:, j], .95) / load
        out[name + "_normalized_force_iqr"] = (np.quantile(force[:, j], .75) - np.quantile(force[:, j], .25)) / load
    out["stride_time_asymmetry"] = abs(out["left_stride_mean_s"] - out["right_stride_mean_s"]) / np.mean(
        [out["left_stride_mean_s"], out["right_stride_mean_s"]])
    out["stance_fraction_asymmetry"] = abs(out["left_stance_fraction"] - out["right_stance_fraction"])
    return {k: float(v) for k, v in out.items()}


def prepare_gai01(out: Path) -> dict:
    folder = raw("gaitpdb")
    for name, sha in REGISTRY.items():
        fetch(URL + name, folder / name, sha)
    ids, y, groups, split, normal, sums = registry(folder)
    fetch_many((URL + normal[i], folder / normal[i], sums[normal[i]]) for i in ids)
    frame = pd.DataFrame([walk_features(folder / normal[i]) for i in ids])
    parts, names = encode_parts(frame.to_numpy(float), y, ids, groups, split, frame.columns.tolist(),
                                log_nonnegative=False)
    return {"unit": "subject"} | write_splits(out, parts, names, classes=CLASSES)


PREPARE = {"GAI-01": prepare_gai01}
