"""MET-03: which of a participant's two dried blood spots was taken one minute after an exhaustive exercise test.

Source: Metabolomics Workbench ST003662 ("Metabolome trajectory of exercise physiology", University of Vienna;
CC BY-NC-ND 4.0), a targeted LC-MS panel of 178 named metabolites in umol/L whole blood, measured with two
separations (AN006015 HILIC, AN006016 reversed phase). The deposit's own mwTab files are read; the REST
`datatable` endpoint is not (it returns rounded values and 0 for NA).

Items: the two samples of every participant with a quantified value in both; the label is the collection point
(After = 1). Reference material, standards, blanks and pools are not items. Inputs: x = (log2(v) - m) / s, with m
and s the mean and SD (n - 1) of log2(v) over the training samples in which the metabolite was quantified; a value
that is not quantified takes the training median of x; a metabolite quantified in fewer than five training samples
is not an input. Unit: the participant (both samples in one split); two participant ids with the same recorded
sex, age, body weight and height are one unit. Split: units in ascending order of sha256("0:" + unit id), cut by
rank (`split_sizes`). The published split was built on Linux x86-64, whose numpy log2 differs in the last bit for
some values: elsewhere about 1% of the inputs can differ by ~1e-15.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np

from . import fetch, raw

SEED = 0
MIN_TRAIN_QUANTIFIED = 5       # a metabolite needs this many quantified training samples to have a scale
ANALYSES = {"AN006015": "HILIC", "AN006016": "reversed phase"}
IDENTITY_FIELDS = ("Sex_Participant", "Age", "Bodyweight_[kg]", "Height_[cm]")
REST = "https://www.metabolomicsworkbench.org/rest/study"
SOURCES = {  # file: (URL, sha256)
    "AN006015_mwtab.txt": (f"{REST}/analysis_id/AN006015/mwtab/txt",
                           "9a5ff3bcf4513aadf34cbe80661b08e5e4ee28f9c0f83e2e0d074df7a28e7c58"),
    "AN006016_mwtab.txt": (f"{REST}/analysis_id/AN006016/mwtab/txt",
                           "e30d71936a5df04155cac2627b1812f45fa2ec7896455a11dd0358b5d365622f"),
    "study_summary.json": (f"{REST}/study_id/ST003662/summary",
                           "e60d09971f25d0a06378434e040cb52ce0f1d9edb04551bca238d186345a8730"),
    "study_analysis.json": (f"{REST}/study_id/ST003662/analysis",
                            "487df557e29e4ac50e053fe8b89623d26da3a4f0d1fedf6b569390c3d1ba76c8"),
    "study_metabolites.json": (f"{REST}/study_id/ST003662/metabolites",
                               "4cf382ee1b0be5ad8824b1b2c33ad44ea6f38c3e67923df5fb8ed2095745604d"),
}


def download() -> Path:
    d = raw("met", "st003662")
    for name, (url, digest) in SOURCES.items():
        fetch(url, d / name, digest)
    return d


# ------------------------------------------------------------------------------------------------ split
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
    """{unit id: split}: units in ascending order of sha256("0:" + id); the first ranks are train, the next dev,
    the last test."""
    order = sorted({str(u) for u in units}, key=_rank)
    k = split_sizes(len(order))
    return {u: "train" if i < k["train"] else "dev" if i < k["train"] + k["dev"] else "test"
            for i, u in enumerate(order)}


SPLIT_RULE = ("units in ascending order of sha256('0:' + unit id); N units: N >= 250 -> 60/20/20; 100 <= N < 250 -> "
              "test = max(50, round(0.40 N)), dev = round(0.15 N), train = the rest; N < 100 -> 50/15/35. The first "
              "ranks are train, the next dev, the last test.")


# ------------------------------------------------------------------------------------------------ inputs
def _token(name: str) -> str:
    """A metabolite name as one token of features.txt: whitespace inside the name becomes '_'."""
    return re.sub(r"\s+", "_", str(name).strip())


def _none(v):
    """A table cell as JSON: None for an empty cell, NaN or the literal NA."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "NA", "nan"):
        return None
    return v.item() if isinstance(v, np.generic) else v


def _standardise(L: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """log2 values (items, metabolites), NaN where not quantified -> (X of the kept metabolites, which are kept,
    the training-fitted constants of every metabolite). Mean, SD (n - 1) and median are over the training items
    in which the metabolite was quantified; a missing value takes the training median."""
    Ltr = L[train]
    n = (~np.isnan(Ltr)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # a metabolite never quantified in training
        mean, med = np.nanmean(Ltr, axis=0), np.nanmedian(Ltr, axis=0)
        sd = np.where(n >= 2, np.nanstd(Ltr, axis=0, ddof=1), np.nan)
    keep = (n >= MIN_TRAIN_QUANTIFIED) & (sd > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z, fill = (L - mean) / sd, (med - mean) / sd
    X = np.where(np.isnan(Z), fill, Z)[:, keep]
    assert np.isfinite(X).all()
    return X, keep, {"n": n, "mean": mean, "sd": sd, "median": med, "fill": fill}


def _scaling(tokens: list[str], keep: np.ndarray, c: dict, n_train: int) -> dict:
    j = np.flatnonzero(keep)
    return {t: {"mean_log2": float(c["mean"][i]), "sd_log2": float(c["sd"][i]), "median_log2": float(c["median"][i]),
                "missing_takes_x": float(c["fill"][i]), "n_quantified_train": int(c["n"][i]),
                "share_quantified_train": float(c["n"][i] / n_train)} for t, i in zip(tokens, j)}


def _percentiles(tokens: list[str], Xtr: np.ndarray) -> dict:
    return {t: [float(np.percentile(Xtr[:, i], q)) for q in (1, 50, 99)] for i, t in enumerate(tokens)}


def _mwtab(path) -> tuple[list[dict], list[str], dict, list[dict]]:
    """One mwTab file -> (sample records, metabolite names in the order of the data block,
    {metabolite: {sample: text}}, the rows of the METABOLITES block)."""
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    records = []
    for ln in lines:
        if ln.startswith("SUBJECT_SAMPLE_FACTORS") and not ln.startswith("#"):
            p = ln.split("\t")
            rec = {"subject": p[1].strip(), "sample": p[2].strip()}
            rec.update(kv.split(":", 1) for kv in p[3].split(" | "))
            rec.update(kv.split("=", 1) for kv in p[4].split("; "))
            records.append({k.strip(): v.strip() for k, v in rec.items()})
    i0, i1 = lines.index("MS_METABOLITE_DATA_START"), lines.index("MS_METABOLITE_DATA_END")
    rows = [ln.split("\t") for ln in lines[i0 + 1:i1]]
    assert rows[0][0] == "Samples" and rows[1][0] == "Factors" and len({len(r) for r in rows}) == 1
    samples = rows[0][1:]
    values = {r[0]: dict(zip(samples, r[1:])) for r in rows[2:]}
    j0, j1 = lines.index("METABOLITES_START"), lines.index("METABOLITES_END")
    mrows = [ln.split("\t") for ln in lines[j0 + 1:j1]]
    ann = [dict(zip(mrows[0], r)) for r in mrows[1:]]
    return records, [r[0] for r in rows[2:]], values, ann


# ------------------------------------------------------------------------------------------------ MET-03
def prepare_exercise_state(out: Path) -> dict:
    d = download()
    parsed = {an: _mwtab(d / f"{an}_mwtab.txt") for an in ANALYSES}
    records = parsed["AN006015"][0]
    assert records == parsed["AN006016"][0] and len(records) == 352          # the same samples in both analyses
    by_sample = {r["sample"]: r for r in records}
    assert len(by_sample) == 352
    summary = json.loads((d / "study_summary.json").read_text())
    analysis = json.loads((d / "study_analysis.json").read_text())
    assert summary["license"] == "CC BY-NC-ND" and {a["units"] for a in analysis.values()} == {"umol/L whole blood"}

    # the panel: the metabolites of the two separations, each in the order of its data block
    names, analysis_of, ann = [], {}, {}
    for an in ANALYSES:
        _, order, values, rows = parsed[an]
        assert set(order) == {r["metabolite_name"] for r in rows} and not set(order) & set(names)
        names += order
        analysis_of.update({m: an for m in order})
        ann.update({r["metabolite_name"]: r for r in rows})
    refmet = {r["metabolite_name"]: r["refmet_name"].strip()
              for r in json.loads((d / "study_metabolites.json").read_text()).values()}
    assert len(names) == 178 and set(refmet) == set(names)
    tokens_all = [_token(n) for n in names]
    assert len(set(tokens_all)) == len(tokens_all)

    def conc(sample: str) -> np.ndarray:
        row = [parsed[analysis_of[m]][2][m][sample] for m in names]
        return np.array([np.nan if v == "NA" else float(v) for v in row])

    # participants and the other 78 records
    is_part = lambda r: r["Sample source"] == "blood" and r["Collectionpoint"] in ("Before", "After")  # noqa: E731
    part = [r for r in records if is_part(r)]
    assert all(r["sample"] == f"{r['subject']}_{r['Collectionpoint']}" for r in part)
    other = [r for r in records if not is_part(r)]
    kinds = {"plasma": "plasma reference material", "Standard": "calibration and quality-control standards",
             "blank": "blanks", "blood": "pooled blood"}
    left_records = {}
    for r in other:
        left_records[kinds[r["Sample source"]]] = left_records.get(kinds[r["Sample source"]], 0) + 1
    subjects = sorted({r["subject"] for r in part}, key=int)
    assert len(part) == 274 and len(subjects) == 137 and len(other) == 78
    assert all(sorted(r["Collectionpoint"] for r in part if r["subject"] == s) == ["After", "Before"] for s in subjects)
    C = {r["sample"]: conc(r["sample"]) for r in part}
    assert all(np.nanmin(v) > 0 for v in C.values() if not np.isnan(v).all())
    measured = {s: all(not np.isnan(C[f"{s}_{w}"]).all() for w in ("Before", "After")) for s in subjects}
    half = [s for s in subjects if not measured[s] and any(not np.isnan(C[f"{s}_{w}"]).all() for w in ("Before", "After"))]
    kept = [s for s in subjects if measured[s]]

    # identity: participant ids that share recorded sex, age, body weight and height are one unit
    info = {s: by_sample[f"{s}_Before"] for s in subjects}
    key = {s: tuple(info[s][f] for f in IDENTITY_FIELDS) for s in subjects}
    unit = {}
    for s in kept:
        same = [t for t in kept if key[t] == key[s] and "NA" not in key[s] and "unknown" not in key[s]] or [s]
        unit[s] = min(same, key=int)
    merged = {u: sorted((s for s in kept if unit[s] == u), key=int) for u in set(unit.values())}
    merged = {u: v for u, v in merged.items() if len(v) > 1}
    part_of = split_units(unit.values())

    rows = [(s, w) for s in kept for w in ("Before", "After")]
    L = np.log2(np.stack([C[f"{s}_{w}"] for s, w in rows]))
    y = np.array([int(w == "After") for _, w in rows])
    group = np.array([unit[s] for s, _ in rows])
    split = np.array([part_of[g] for g in group])
    X, keep, const = _standardise(L, split == "train")
    tokens = [t for t, k in zip(tokens_all, keep) if k]
    quantified = ~np.isnan(L[:, keep])
    sex = np.array([info[s]["Sex_Participant"] for s, _ in rows])
    run = np.array([info[s]["Date_Measurement"] for s, _ in rows])
    per = {}
    for sp in ("train", "dev", "test"):
        k = split == sp
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=y[k].astype(np.int64), group=group[k],
                            participant=np.array([s for s, _ in rows])[k],
                            sample=np.array([f"{s}_{w}" for s, w in rows])[k],
                            sex=sex[k], measured_on=run[k], quantified=quantified[k])
        per[sp] = {"n": int(k.sum()), "units": int(len(set(group[k]))),
                   "participants": int(len({s for (s, _), kk in zip(rows, k) if kk})), "positive": int(y[k].sum()),
                   "share_of_values_not_quantified": float(1 - quantified[k].mean()),
                   "sex": {v: int(len({s for (s, _), kk in zip(rows, k) if kk and info[s]["Sex_Participant"] == v}))
                           for v in sorted(set(sex))}}
    assert not set(group[split == "train"]) & set(group[split != "train"])
    assert not set(group[split == "dev"]) & set(group[split == "test"])
    (out / "features.txt").write_text("\n".join(tokens) + "\n")
    table = {}
    for n, t, k in zip(names, tokens_all, keep):
        if k:
            a = ann[n]
            table[t] = {"name": n, "analysis": analysis_of[n], "separation": ANALYSES[analysis_of[n]],
                        "refmet_name": _none(refmet[n]), "hmdb_name": _none(a.get("ID_HMDB_Name")),
                        "formula": _none(a.get("Formula")), "hmdb": _none(a.get("ID_HMDB")),
                        "kegg": _none(a.get("ID_KEGG")), "chebi": _none(a.get("ID_ChEBI"))}
    n_tr = int((split == "train").sum())
    dropped = {n: int(const["n"][i]) for i, n in enumerate(names) if not keep[i]}
    return {
        "task": "exercise_state", "features": tokens, "n_features": len(tokens), "feature_table": table,
        "feature_train_p01_p50_p99": _percentiles(tokens, X[split == "train"]),
        "scaling": _scaling(tokens, keep, const, n_tr),
        "input": {"value": "concentration of the metabolite in umol per litre of whole blood, as deposited",
                  "transform": "x = (log2(concentration) - mean) / sd; mean and sd (n - 1) of the log2 value over the "
                               "training samples in which the metabolite was quantified",
                  "missing": "a metabolite with no value in a sample (NA in the deposit, which states no detection "
                             "limit) takes the training median of its x",
                  "min_train_quantified": MIN_TRAIN_QUANTIFIED},
        "source": {"name": "Metabolomics Workbench ST003662, \"Metabolome trajectory of exercise physiology - a "
                           "comprehensive study of healthy male and female athletes\" (University of Vienna; released "
                           "2025-05-14; CC BY-NC-ND 4.0): dried blood spots taken before and one minute after an "
                           "exhaustive cycle-ergometer test, targeted LC-MS with two separations in one run "
                           "(AN006015 HILIC, AN006016 reversed phase)",
                   "license": summary["license"], "license_url": summary["license_url"],
                   "units": "umol/L whole blood"},
        "n_source_records": len(records), "n": int(len(y)), "split": per, "split_rule": SPLIT_RULE,
        "unit": "participant (SUBJECT of the mwTab sample records); two samples each, always in one split",
        "label": "Collectionpoint of the sample record: After = 1 (one minute after exhaustion), Before = 0 (resting "
                 "phase before the test)",
        "participants": {"in_the_deposit": len(subjects), "with_both_samples_quantified": len(kept),
                         "units_after_identity_merge": int(len(set(unit.values())))},
        "identity_merge": {"rule": "participant ids with the same recorded " + ", ".join(IDENTITY_FIELDS) + " (none "
                                   "of them NA) are one unit; the deposit does not state that they are one person",
                           "merged": merged},
        "left_out": {**{f"records that are not participant samples: {k}": v for k, v in sorted(left_records.items())},
                     "participants with no quantified value in either sample": len(subjects) - len(kept) - len(half),
                     "participants with only one quantified sample": len(half),
                     f"metabolites quantified in fewer than {MIN_TRAIN_QUANTIFIED} training samples": len(dropped)},
        "left_out_participants": [s for s in subjects if not measured[s]],
        "left_out_metabolites_n_quantified_train": dropped,
        "n_source_features": {"all": len(names), **{an: sum(v == an for v in analysis_of.values()) for an in ANALYSES},
                              "with_refmet_name": sum(bool(v) for v in refmet.values())},
        "not_inputs": ["collection point", "sex, age, body size, diet, medication and training fields",
                       "date of collection and of measurement", "fitness and performance measurements of the test"],
        "seed": SEED, "versions": {"numpy": np.__version__}}


PREPARE = {"MET-03": prepare_exercise_state}
