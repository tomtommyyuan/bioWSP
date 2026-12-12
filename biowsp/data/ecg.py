"""ECG: three questions asked of electrocardiograms, each answered from named measurements of the waveform.

ECG-01  MIT-BIH Arrhythmia Database 1.0.0 (ODC-By 1.0): the AAMI EC57 class (N, S, V, F) of a beat, as WFDB's
        `bxb.c` (`amap`) maps the cardiologists' beat labels. A beat is one found by GQRS, not an annotated position;
        it takes the class of the reference beat within 150 ms of it, one to one, closest pairs first. The four
        records with paced beats are left out and unclassifiable beats (class Q) are not items. Inputs: 17
        measurements of the beat in lead MLII. Unit: the patient (records 201 and 202 are one patient).
ECG-02  MIT-BIH Atrial Fibrillation Database 1.0.0 (ODC-By 1.0): whether AFIB covers at least half of a 30-second
        window (AFL, J and N are negatives). Inputs: 14 RR-interval and pre-beat measurements of the window. Unit:
        the record. Missing values take the training median of the feature.
ECG-03  PTB-XL 1.0.3 (CC BY 4.0): whether a record carries a statement of the diagnostic class MI, at any stated
        likelihood (the dataset's own aggregation). Inputs: 93 ECGdeli measurements released in PTB-XL+ 1.0.1.
        Unit: the patient; folds 1-8 train, 9 dev, 10 test. Missing values take the training median.

The measurements of ECG-01 and ECG-02 are made by `_ecg_measure`, which never opens an annotation; the reference
annotations are read here, separately, and joined to the measurements by record and sample. Inputs keep their
physical units. ECG-01 and ECG-02 split units by rank of sha256("0:" + unit id) (`rank_split`). Reading the WFDB
records needs the `wfdb` package; ECG-03 needs pandas.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import numpy as np

from . import _ecg_measure as sig
from . import fetch, raw

SEED = 0
SPLITS = ("train", "dev", "test")
PHYSIONET = "https://physionet.org/files"
SHA256SUMS = {  # sha256 of each release's own checksum list; every file fetched is checked against that list
    "mitdb/1.0.0": "b61158a96d5f2ca80edfb354a9a66a6324836c390a84e1966dcee2b907d6be43",
    "afdb/1.0.0": "8f3ab7b38bf0591235680a855d6a7f00fe8fdaf2e457fa4c00edad2c735e0d9a",
    "ptb-xl/1.0.3": "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d",
    "ptb-xl-plus/1.0.1": "1bed47b5cc4584f0b2fd9da66187efd473f43f0410392669aa3435bb8fd5bd10",
}


def physionet(release: str, names, dest: Path) -> Path:
    """Files of a PhysioNet release -> `dest`, each checked against the release's SHA256SUMS.txt."""
    sums_file = fetch(f"{PHYSIONET}/{release}/SHA256SUMS.txt", dest / "SHA256SUMS.txt", SHA256SUMS[release])
    sums = {ln.split(None, 1)[1].strip(): ln.split()[0] for ln in sums_file.read_text().splitlines() if ln.strip()}
    for name in names:
        fetch(f"{PHYSIONET}/{release}/{name}", dest / name, sums[name])
    return dest


def download_mitdb() -> Path:
    d = physionet("mitdb/1.0.0", ["RECORDS"], raw("ecg", "mitdb"))
    records = [r for r in (d / "RECORDS").read_text().split() if r not in sig.MITDB_PACED]
    return physionet("mitdb/1.0.0", [f"{r}.{e}" for r in records for e in ("hea", "dat", "atr")], d)


def download_afdb() -> Path:
    d = physionet("afdb/1.0.0", ["RECORDS"], raw("ecg", "afdb"))
    records = [r for r in (d / "RECORDS").read_text().split() if r not in sig.AFDB_NO_SIGNAL]
    return physionet("afdb/1.0.0", [f"{r}.{e}" for r in records for e in ("hea", "dat", "atr")], d)


def download_ptbxl() -> tuple[Path, Path]:
    a = physionet("ptb-xl/1.0.3", ["ptbxl_database.csv", "scp_statements.csv"], raw("ecg", "ptbxl"))
    b = physionet("ptb-xl-plus/1.0.1", ["features/ecgdeli_features.csv", "features/feature_description.csv"],
                  raw("ecg", "ptbxl_plus"))
    return a, b / "features"


# ------------------------------------------------------------------------------------------------ shared
def rank_split(units) -> dict[str, list[str]]:
    """The units in ascending order of sha256("0:unit"), cut by rank into train, dev and test. N >= 250: 60/20/20;
    100 <= N < 250: test = max(50, round(0.40 N)), dev = round(0.15 N); N < 100: test = round(0.35 N),
    dev = round(0.15 N); train is the rest. Halves round up."""
    u = sorted({str(x) for x in units}, key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest())
    n = len(u)
    rnd = lambda v: int(math.floor(v + 0.5))  # noqa: E731
    if n >= 250:
        n_test = n_dev = rnd(0.20 * n)
    elif n >= 100:
        n_test, n_dev = max(50, rnd(0.40 * n)), rnd(0.15 * n)
    else:
        n_test, n_dev = rnd(0.35 * n), rnd(0.15 * n)
    n_train = n - n_dev - n_test
    return {"train": u[:n_train], "dev": u[n_train:n_train + n_dev], "test": u[n_train + n_dev:]}


SPLIT_RULE = ("units in ascending order of sha256('0:' + unit id), cut by rank into train, dev, test; fewer than 100 "
              "units: test = round(0.35 N), dev = round(0.15 N), train the rest")


def _percentiles(X: np.ndarray, names) -> dict:
    return {n: [float(np.percentile(X[:, i], q)) for q in (1, 50, 99)] for i, n in enumerate(names)}


def _save(out: Path, split: str, **arrays) -> None:
    np.savez_compressed(out / f"{split}.npz", **arrays)


def _fill(Xs: dict) -> tuple[dict, np.ndarray, dict]:
    """Missing values take the training median of their feature. (filled, the medians, the masks of what was missing)."""
    med = np.nanmedian(Xs["train"], axis=0)
    return ({s: np.where(np.isnan(X), med, X) for s, X in Xs.items()}, med, {s: np.isnan(X) for s, X in Xs.items()})


def _clean(s) -> str:
    return (s or "").replace("\x00", "").strip()


# ------------------------------------------------------------------------------------------------ ECG-01
MITDB_SAME_PERSON = {"202": "201"}                # the database directory: records 201 and 202 are one subject
# The AAMI EC38/EC57 beat classes, as `amap()` of WFDB's bxb.c codes them from the annotation codes of ecgcodes.h.
# N: NORMAL, LBBB, RBBB, BBB. S: APC, ABERR, NPC, SVPB, and the escape beats AESC, NESC, SVESC. V: PVC, RONT, VESC.
# F: FUSION. Q (not a class here): UNKNOWN, PACE, PFUS, LEARN.
BEAT_CLASS = {"N": 0, "L": 0, "R": 0, "B": 0,
              "A": 1, "a": 1, "J": 1, "S": 1, "e": 1, "j": 1, "n": 1,
              "V": 2, "r": 2, "E": 2,
              "F": 3}
BEAT_UNCLASSIFIED = ("Q", "/", "f", "?")
BEAT_CLASSES = ["normal", "supraventricular_ectopic", "ventricular_ectopic", "fusion"]
MATCH_S = 0.150                                   # the match window of bxb (its manual page: default 0.15 s)


def mitdb_annotations(d: Path) -> dict:
    """Every reference annotation of the records without paced beats: record, sample, symbol."""
    import wfdb

    rec_col, sample, symbol = [], [], []
    for r in [r for r in (d / "RECORDS").read_text().split() if r not in sig.MITDB_PACED]:
        a = wfdb.rdann(str(d / r), "atr")
        rec_col += [r] * len(a.sample)
        sample += [int(s) for s in a.sample]
        symbol += list(a.symbol)
    return {"record": np.array(rec_col), "sample": np.array(sample, dtype=np.int64), "symbol": np.array(symbol)}


def match_beats(detected: np.ndarray, reference: np.ndarray, tolerance: int) -> np.ndarray:
    """For every detected beat the index of its reference beat, or -1. One to one: among all pairs no more than
    `tolerance` samples apart the closest are paired first (ties: the earlier detected beat, then the earlier
    reference beat), and each beat is used once. Both arrays are sorted sample indices."""
    detected, reference = np.asarray(detected, dtype=np.int64), np.asarray(reference, dtype=np.int64)
    lo = np.searchsorted(reference, detected - tolerance, side="left")
    hi = np.searchsorted(reference, detected + tolerance, side="right")
    pairs = sorted((abs(int(detected[i]) - int(reference[j])), i, j) for i in range(len(detected))
                   for j in range(lo[i], hi[i]))
    out, used = np.full(len(detected), -1, dtype=np.int64), np.zeros(len(reference), dtype=bool)
    for _, i, j in pairs:
        if out[i] < 0 and not used[j]:
            out[i], used[j] = j, True
    return out


def prepare_mitbih_beat_type(out: Path) -> dict:
    d = download_mitdb()
    z = sig.measure_database("mitdb", d)
    names, units = [str(n) for n in z["feature_names"]], [str(u) for u in z["feature_units"]]
    desc = [str(x) for x in z["feature_descriptions"]]
    a = mitdb_annotations(d)
    records = sorted(z["per_record"])
    assert len(records) == 44 and not set(records) & set(sig.MITDB_PACED) and sorted(set(a["record"])) == records
    known = set(BEAT_CLASS) | set(BEAT_UNCLASSIFIED)
    unit_of = {r: MITDB_SAME_PERSON.get(r, r) for r in records}
    split_of = {u: s for s, us in rank_split(unit_of.values()).items() for u in us}

    rows = {s: {k: [] for k in ("X", "y", "unit", "record", "sample", "symbol")} for s in SPLITS}
    every = BEAT_CLASSES + ["unclassifiable"]
    audit = {s: {"records": 0, "detected_beats": 0, "measured_beats": 0, "measured_without_reference_beat": 0,
                 "measured_matched_to_unclassifiable_beat": 0, "reference_beats": dict.fromkeys(every, 0),
                 "reference_beats_scored": dict.fromkeys(BEAT_CLASSES, 0),
                 "reference_beats_not_detected": dict.fromkeys(every, 0),
                 "reference_beats_detected_but_not_measured": dict.fromkeys(every, 0)} for s in SPLITS}
    offsets = []
    for r in records:
        fs = z["per_record"][r]["fs"]
        tol = int(round(MATCH_S * fs))
        s, au = split_of[unit_of[r]], audit[split_of[unit_of[r]]]
        k = a["record"] == r
        sym = a["symbol"][k]
        beat = np.array([c in known for c in sym])
        ref, ref_sym = a["sample"][k][beat], sym[beat]
        cls = np.array([BEAT_CLASS.get(c, -1) for c in ref_sym])
        det = z["beats_sample"][z["beats_record"] == r]                    # every fiducial of the record
        j = match_beats(det, ref, tol)
        m = z["record"] == r                                              # the measured beats, a subset of `det`
        pos = np.searchsorted(det, z["sample"][m])
        assert (det[pos] == z["sample"][m]).all()
        jm = j[pos]
        item = (jm >= 0) & (cls[np.maximum(jm, 0)] >= 0)
        cname = lambda c: BEAT_CLASSES[c] if c >= 0 else "unclassifiable"  # noqa: E731
        measured_ref = np.zeros(len(ref), dtype=bool)
        measured_ref[jm[jm >= 0]] = True
        matched_ref = np.zeros(len(ref), dtype=bool)
        matched_ref[j[j >= 0]] = True
        for c in range(-1, 4):
            au["reference_beats"][cname(c)] += int((cls == c).sum())
            au["reference_beats_not_detected"][cname(c)] += int(((cls == c) & ~matched_ref).sum())
            au["reference_beats_detected_but_not_measured"][cname(c)] += int(((cls == c) & matched_ref & ~measured_ref).sum())
            if c >= 0:
                au["reference_beats_scored"][cname(c)] += int(((cls == c) & measured_ref).sum())
        au["records"] += 1
        au["detected_beats"] += int(len(det))
        au["measured_beats"] += int(m.sum())
        au["measured_without_reference_beat"] += int((jm < 0).sum())
        au["measured_matched_to_unclassifiable_beat"] += int(((jm >= 0) & ~item).sum())
        offsets.append((z["sample"][m][item] - ref[jm[item]]) / fs * 1000.0 if s != "test" else np.zeros(0))
        rw = rows[s]
        rw["X"].append(z["X"][m][item]); rw["y"].append(cls[jm[item]])
        rw["unit"] += [unit_of[r]] * int(item.sum()); rw["record"] += [r] * int(item.sum())
        rw["sample"].append(z["sample"][m][item]); rw["symbol"].append(ref_sym[jm[item]])
    per, Xtr = {}, None
    for s in SPLITS:
        X, y = np.concatenate(rows[s]["X"]), np.concatenate(rows[s]["y"]).astype(np.int64)
        unit = np.array(rows[s]["unit"])
        assert np.isfinite(X).all() and X.shape[1] == len(names)
        _save(out, s, X=X, y=y, unit=unit, record=np.array(rows[s]["record"]),
              sample=np.concatenate(rows[s]["sample"]).astype(np.int64), symbol=np.concatenate(rows[s]["symbol"]))
        Xtr = X if s == "train" else Xtr
        sy, sc = np.unique(np.concatenate(rows[s]["symbol"]), return_counts=True)
        per[s] = {"n": int(len(y)), "units": int(len(set(unit))), "unit_ids": sorted(set(unit.tolist())),
                  "counts": np.bincount(y, minlength=4).tolist(),
                  "units_with_class": [int(len(set(unit[y == c]))) for c in range(4)],
                  "by_annotation_symbol": dict(zip(sy.tolist(), sc.tolist())), **audit[s]}
    off = np.concatenate(offsets)
    (out / "features.txt").write_text("\n".join(names) + "\n")

    def total(key: str) -> int:
        """A count of `per`, summed over the splits (and over the four classes where it is kept by class)."""
        v = [per[s][key] for s in SPLITS]
        return int(sum(sum(x[c] for c in BEAT_CLASSES) if isinstance(x, dict) else x for x in v))

    return {
        "task": "mitbih_beat_type", "features": names, "n_features": len(names), "feature_units": dict(zip(names, units)),
        "feature_descriptions": dict(zip(names, desc)), "feature_train_p01_p50_p99": _percentiles(Xtr, names),
        "classes": BEAT_CLASSES, "beat_class_of_annotation_symbol": {k: BEAT_CLASSES[v] for k, v in BEAT_CLASS.items()},
        "unclassifiable_symbols": list(BEAT_UNCLASSIFIED),
        "class_map_source": "amap() of WFDB bxb.c, the reference implementation of the ANSI/AAMI EC38 and EC57 "
                            "beat-by-beat comparison; escape beats (e, j, n) are class S there",
        "source": {"name": "MIT-BIH Arrhythmia Database 1.0.0 (PhysioNet, doi:10.13026/C2F305), Open Data Commons "
                           "Attribution License v1.0"},
        "lead": "MLII", "sampling_rate_hz": 360, "detector": "wfdb.processing.gqrs_detect, default parameters",
        "alignment": "detected beats (GQRS marks moved to the peak of the main deflection); a detected beat takes the "
                     "class of the reference beat within 150 ms, one to one, closest pairs first",
        "match_window_ms": 1000 * MATCH_S,
        "fiducial_minus_reference_ms_train_dev": {"median": float(np.median(off)), "p01": float(np.percentile(off, 1)),
                                                  "p99": float(np.percentile(off, 99)),
                                                  "share_within_10_ms": float(np.mean(np.abs(off) <= 10))},
        "records": {"listed": 48, "left_out_paced": list(sig.MITDB_PACED), "used": len(records)},
        "identities_merged": {"201": ["201", "202"]}, "n_units": len(set(unit_of.values())),
        "left_out": {"records with paced beats (102, 104, 107, 217), as the AAMI recommended practice does": 4,
                     "detected beats with no reference beat within 150 ms": total("measured_without_reference_beat"),
                     "detected beats whose reference beat is unclassifiable (class Q)":
                         total("measured_matched_to_unclassifiable_beat"),
                     "reference beats of the four classes that the detector missed": total("reference_beats_not_detected"),
                     "reference beats of the four classes detected at the edge of a record and not measured":
                         total("reference_beats_detected_but_not_measured")},
        "n": int(sum(per[s]["n"] for s in SPLITS)), "split": per, "split_rule": SPLIT_RULE,
        "unit_id": "the record name; record 202 takes the id of record 201",
        "missing_values": "none: every measured beat has all 17 measurements",
        "training_fitted_constants": {}, "seed": SEED, "versions": {"numpy": np.__version__}}


# ------------------------------------------------------------------------------------------------ ECG-02
AFDB_RHYTHMS = ("N", "AFIB", "AFL", "J")          # stored as codes 0..3 in that order; -1 before the first annotation
AF_MAJORITY = 0.5                                 # a window is AF when AFIB covers at least this share of it
AF_CLASSES = ["other_rhythm", "atrial_fibrillation"]


def afdb_rhythm(d: Path) -> tuple[dict, dict]:
    """(every rhythm annotation of the records with a signal: record, sample, rhythm; {record: length in samples})."""
    import wfdb

    rec_col, sample, rhythm, length = [], [], [], {}
    for r in [r for r in (d / "RECORDS").read_text().split() if r not in sig.AFDB_NO_SIGNAL]:
        a = wfdb.rdann(str(d / r), "atr")
        length[r] = int(wfdb.rdheader(str(d / r)).sig_len)
        for s, symb, note in zip(a.sample, a.symbol, a.aux_note):
            name = _clean(note).lstrip("(")
            if symb == "+" and name in AFDB_RHYTHMS:
                rec_col.append(r); sample.append(int(s)); rhythm.append(name)
    return {"record": np.array(rec_col), "sample": np.array(sample, dtype=np.int64), "rhythm": np.array(rhythm)}, length


def window_rhythm(starts: np.ndarray, size: int, ann_sample: np.ndarray, ann_rhythm: np.ndarray, length: int) -> dict:
    """What the rhythm annotation says about each window [start, start + size) of one record: the share of the
    window under each rhythm, the rhythm with the largest share, and the number of rhythm changes inside it.
    A rhythm annotation holds from its sample to the next one (or the end of the record)."""
    order = np.argsort(ann_sample, kind="stable")
    ann_sample, ann_rhythm = np.asarray(ann_sample)[order], np.asarray(ann_rhythm)[order]
    code = np.full(length, -1, dtype=np.int8)
    for i, (s, r) in enumerate(zip(ann_sample, ann_rhythm)):
        code[int(s): int(ann_sample[i + 1]) if i + 1 < len(ann_sample) else length] = AFDB_RHYTHMS.index(str(r))
    out = {}
    w = np.stack([code[int(s): int(s) + size] for s in starts]) if len(starts) else np.zeros((0, size), dtype=np.int8)
    for k, name in enumerate(AFDB_RHYTHMS):
        out[name] = (w == k).mean(axis=1)
    out["unannotated"] = (w == -1).mean(axis=1)
    share = np.stack([out[n] for n in AFDB_RHYTHMS] + [out["unannotated"]], axis=1)
    out["major"] = np.where(share.argmax(axis=1) == len(AFDB_RHYTHMS), -1, share.argmax(axis=1)).astype(np.int8)
    inner = ann_sample[1:]                                   # the first annotation starts the record's rhythm
    out["changes"] = np.array([int(((inner > s) & (inner < s + size)).sum()) for s in starts], dtype=np.int64)
    return out


def prepare_afdb_af_rhythm(out: Path) -> dict:
    d = download_afdb()
    z = sig.measure_database("afdb", d)
    names, units = [str(n) for n in z["feature_names"]], [str(u) for u in z["feature_units"]]
    desc = [str(x) for x in z["feature_descriptions"]]
    a, length = afdb_rhythm(d)
    records = sorted(z["per_record"])
    assert len(records) == 23 and not set(records) & set(sig.AFDB_NO_SIGNAL) and sorted(set(a["record"])) == records
    split_of = {u: s for s, us in rank_split(records).items() for u in us}
    fs = z["per_record"][records[0]]["fs"]
    size = int(round(sig.WINDOW_S * fs))
    rows = {s: {k: [] for k in ("X", "y", "unit", "start", "af_fraction", "afl_fraction", "j_fraction", "major", "changes")}
            for s in SPLITS}
    unannotated = {}
    for r in records:
        s = split_of[r]
        assert z["per_record"][r]["fs"] == fs and z["per_record"][r]["n_samples"] == length[r]
        m = z["record"] == r
        k = a["record"] == r
        lab = window_rhythm(z["start"][m], size, a["sample"][k], a["rhythm"][k], length[r])
        unannotated[r] = int(a["sample"][k].min())
        rw = rows[s]
        rw["X"].append(z["X"][m]); rw["y"].append((lab["AFIB"] >= AF_MAJORITY).astype(np.int64))
        rw["unit"] += [r] * int(m.sum()); rw["start"].append(z["start"][m])
        rw["af_fraction"].append(lab["AFIB"]); rw["afl_fraction"].append(lab["AFL"]); rw["j_fraction"].append(lab["J"])
        rw["major"].append(lab["major"]); rw["changes"].append(lab["changes"])
    Xs, med, miss = _fill({s: np.concatenate(rows[s]["X"]) for s in SPLITS})
    per = {}
    for s in SPLITS:
        y, unit = np.concatenate(rows[s]["y"]), np.array(rows[s]["unit"])
        af, major, changes = (np.concatenate(rows[s][k]) for k in ("af_fraction", "major", "changes"))
        assert np.isfinite(Xs[s]).all()
        _save(out, s, X=Xs[s], y=y, unit=unit, start=np.concatenate(rows[s]["start"]).astype(np.int64),
              af_fraction=af, afl_fraction=np.concatenate(rows[s]["afl_fraction"]),
              j_fraction=np.concatenate(rows[s]["j_fraction"]), rhythm_major=major, rhythm_changes=changes, missing=miss[s])
        share = {u: float(y[unit == u].mean()) for u in sorted(set(unit.tolist()))}
        per[s] = {"n": int(len(y)), "units": int(len(share)), "unit_ids": sorted(share), "positive": int(y.sum()),
                  "prevalence": float(y.mean()), "counts": [int((y == 0).sum()), int((y == 1).sum())],
                  "units_with_class": [int(sum(v < 1 for v in share.values())), int(sum(v > 0 for v in share.values()))],
                  "positive_share_by_unit": share,
                  "windows_by_rhythm_with_largest_share": {n: int((major == k).sum()) for k, n in enumerate(AFDB_RHYTHMS)}
                  | {"unannotated": int((major == -1).sum())},
                  "windows_with_a_rhythm_change": int((changes > 0).sum()),
                  "windows_partly_af": int(((af > 0) & (af < 1)).sum()),
                  "windows_with_af_share_between_0.25_and_0.75": int(((af > 0.25) & (af < 0.75)).sum()),
                  "windows_with_a_missing_value": int(miss[s].any(axis=1).sum()),
                  "windows_with_a_missing_value_by_unit": {u: int(miss[s][unit == u].any(axis=1).sum()) for u in sorted(share)},
                  "feature_missing_rate": dict(zip(names, miss[s].mean(axis=0).tolist()))}
    (out / "features.txt").write_text("\n".join(names) + "\n")
    return {
        "task": "afdb_af_rhythm", "features": names, "n_features": len(names), "feature_units": dict(zip(names, units)),
        "feature_descriptions": dict(zip(names, desc)), "feature_train_p01_p50_p99": _percentiles(Xs["train"], names),
        "classes": AF_CLASSES,
        "label_rule": "1 when the rhythm annotation AFIB covers at least half of the 30-second window; AFL, J and N "
                      "(all other rhythms) are 0 and are kept",
        "source": {"name": "MIT-BIH Atrial Fibrillation Database 1.0.0 (PhysioNet, doi:10.13026/C2MW2D), Open Data "
                           "Commons Attribution License v1.0"},
        "lead": "the first signal (ECG1)", "sampling_rate_hz": fs, "window_s": sig.WINDOW_S,
        "detector": "wfdb.processing.gqrs_detect, default parameters",
        "records": {"listed": 25, "left_out_without_signal": list(sig.AFDB_NO_SIGNAL), "used": len(records)},
        "n_units": len(records), "unit_id": "the record name",
        "independence": "the database does not say which records come from the same person; a record is the unit and "
                        "is not a verified person",
        "left_out": {"records without a signal file (00735, 03665)": 2,
                     "samples after the last complete 30-second window of a record": int(sum(length[r] % size for r in records))},
        "samples_before_the_first_rhythm_annotation": unannotated,
        "n": int(sum(per[s]["n"] for s in SPLITS)), "split": per, "split_rule": SPLIT_RULE,
        "missing_fill": "the training median of the feature",
        "training_fitted_constants": {"missing_fill_median": dict(zip(names, med.tolist()))},
        "seed": SEED, "versions": {"numpy": np.__version__}}


# ------------------------------------------------------------------------------------------------ ECG-03
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
PTBXL_GLOBAL = ("RR_Mean_Global", "PQ_Int_Global", "PR_Int_Global", "P_Dur_Global", "QRS_Dur_Global", "QT_Int_Global",
                "QT_IntFramingham_Global", "T_Dur_Global", "HA__Global")
PTBXL_PER_LEAD = ("P_Amp", "P_Morph", "Q_Amp", "R_Amp", "S_Amp", "ST_Elev", "T_Amp")
PTBXL_FEATURES = PTBXL_GLOBAL + tuple(f"{fam}_{lead}" for fam in PTBXL_PER_LEAD for lead in LEADS)
PTBXL_FOLDS = {"train": (1, 2, 3, 4, 5, 6, 7, 8), "dev": (9,), "test": (10,)}
PTBXL_SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")       # bit k of `superclasses`
PTBXL_DB_COLUMNS = ("ecg_id", "patient_id", "scp_codes", "strat_fold", "validated_by_human",
                    "initial_autogenerated_report")           # the only columns of ptbxl_database.csv that are read
MI_CLASSES = ["no_mi_statement", "mi_statement"]
PTBXL_UNIT = {"integer": "code"}                               # the table's unit for its two category codes


def ptbxl_feature_rule(description) -> list[str]:
    """The input columns, from the release's own feature description and nothing else: every ECGdeli measurement
    once, at the coarsest level the table gives it. A whole-record value (`*_Global`; ECGdeli's `*_max` and
    `elHA`) is taken; a per-lead measurement (`*_X`) is taken in all 12 leads only where ECGdeli has no
    whole-record value of the same stem. No label, statement or patient column can enter by this rule."""
    e = description[description["ecgdeli_feature"].notna()]
    whole = {n[:-len("_max")] for n in e["ecgdeli_feature"] if n.endswith("_max")}
    out = []
    for ident, name in zip(e["id"], e["ecgdeli_feature"]):
        if ident.endswith("_Global"):
            out.append(ident)
        elif name.endswith("_X") and name[:-len("_X")] not in whole:
            out += [ident[:-len("X")] + lead for lead in LEADS]
    return out


def _ptbxl_description(description) -> tuple[dict, dict]:
    """(unit, text) of every input, from feature_description.csv: the release's own words, the lead filled in."""
    row = {r["id"]: r for _, r in description.iterrows()}
    unit, text = {}, {}
    for f in PTBXL_FEATURES:
        lead = f.rsplit("_", 1)[1]
        r = row[f] if lead == "Global" else row[f[:-len(lead)] + "X"]
        unit[f] = PTBXL_UNIT.get(r["unit"], r["unit"])
        t = " ".join(str(r["description"]).split())
        t = t.replace(" for KIT, Glasgow & GE only between -2 and 2", "")   # a remark about the other two tables
        text[f] = (t.replace("lead X", f"lead {lead}") if lead != "Global" else t) + f" (ECGdeli `{r['ecgdeli_feature']}`)"
    return unit, text


def prepare_ptbxl_mi(out: Path) -> dict:
    import pandas as pd

    ptbxl, plus = download_ptbxl()
    db = pd.read_csv(ptbxl / "ptbxl_database.csv", usecols=list(PTBXL_DB_COLUMNS))
    st = pd.read_csv(ptbxl / "scp_statements.csv", index_col=0)
    description = pd.read_csv(plus / "feature_description.csv")
    assert sorted(ptbxl_feature_rule(description)) == sorted(PTBXL_FEATURES), "PTBXL_FEATURES is not what the rule gives"
    table = pd.read_csv(plus / "ecgdeli_features.csv", usecols=["ecg_id", *PTBXL_FEATURES])
    assert len(db) == 21799 and db["ecg_id"].is_unique and db["patient_id"].nunique() == 18869
    assert table["ecg_id"].is_unique and set(table["ecg_id"]) == set(db["ecg_id"]), "feature rows and records differ"
    X = table.set_index("ecg_id").loc[db["ecg_id"], list(PTBXL_FEATURES)].to_numpy(dtype=np.float64)
    diag = st[st["diagnostic"] == 1]
    cls_of = diag["diagnostic_class"].to_dict()
    mi = sorted(k for k, v in cls_of.items() if v == "MI")
    codes = [ast.literal_eval(c) for c in db["scp_codes"]]
    assert all(k in st.index for c in codes for k in c), "a record carries a statement scp_statements.csv does not list"
    y = np.array([int(any(cls_of.get(k) == "MI" for k in c)) for c in codes], dtype=np.int64)
    likelihood = np.array([max([float(v) for k, v in c.items() if cls_of.get(k) == "MI"], default=-1.0) for c in codes])
    sup = np.array([sum(1 << b for b, name in enumerate(PTBXL_SUPERCLASSES) if any(cls_of.get(k) == name for k in c))
                    for c in codes], dtype=np.uint8)
    patient = db["patient_id"].to_numpy()
    assert np.all(patient == np.round(patient))
    patient = patient.astype(np.int64)
    fold = db["strat_fold"].to_numpy()
    part = {s: np.isin(fold, f) for s, f in PTBXL_FOLDS.items()}
    assert sum(int(p.sum()) for p in part.values()) == len(db)
    for a_, b_ in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not set(patient[part[a_]]) & set(patient[part[b_]]), f"a patient is in {a_} and {b_}"
    Xs, med, miss = _fill({s: X[part[s]] for s in SPLITS})
    human = db["validated_by_human"].to_numpy(dtype=bool)
    auto = db["initial_autogenerated_report"].to_numpy(dtype=bool)
    per = {}
    for s in SPLITS:
        k = part[s]
        _save(out, s, X=Xs[s], y=y[k], unit=patient[k], ecg_id=db["ecg_id"].to_numpy()[k], missing=miss[s],
              mi_likelihood=likelihood[k], superclasses=sup[k], validated_by_human=human[k])
        lk, neg = likelihood[k][y[k] == 1], sup[k][y[k] == 0]
        per[s] = {"n": int(k.sum()), "units": int(len(set(patient[k]))), "folds": list(PTBXL_FOLDS[s]),
                  "positive": int(y[k].sum()), "prevalence": float(y[k].mean()),
                  "counts": [int((y[k] == 0).sum()), int((y[k] == 1).sum())],
                  "units_with_class": [int(len(set(patient[k][y[k] == c]))) for c in (0, 1)],
                  "positives_by_highest_mi_likelihood": {
                      "100": int((lk == 100).sum()), "50 to 99": int(((lk >= 50) & (lk < 100)).sum()),
                      "1 to 49": int(((lk > 0) & (lk < 50)).sum()), "0 (unknown)": int((lk == 0).sum())},
                  "negatives_by_superclass": {name: int(((neg >> b) & 1).sum()) for b, name in enumerate(PTBXL_SUPERCLASSES)
                                              if name != "MI"} | {"no diagnostic statement": int((neg == 0).sum())},
                  "records_validated_by_human": int(human[k].sum()),
                  "records_with_initial_autogenerated_report": int(auto[k].sum()),
                  "records_with_autogenerated_report_not_validated_by_human": int((auto[k] & ~human[k]).sum()),
                  "records_not_validated_by_human": int((~human[k]).sum()),
                  "records_with_a_missing_value": int(miss[s].any(axis=1).sum()),
                  "records_with_every_value_missing": int(miss[s].all(axis=1).sum()),
                  "feature_missing_rate": dict(zip(PTBXL_FEATURES, miss[s].mean(axis=0).tolist()))}
    unit, text = _ptbxl_description(description)
    (out / "features.txt").write_text("\n".join(PTBXL_FEATURES) + "\n")
    col = {f: Xs["train"][:, i] for i, f in enumerate(PTBXL_FEATURES)}
    qrs = {}
    for lead in LEADS:                                        # label-free: the training rows of the feature table only
        q_, r_, s_ = (col[f"{w}_Amp_{lead}"] for w in "QRS")
        qrs[lead] = {"r_negative": float(np.mean(r_ < 0)),
                     "r_largest_in_absolute_value": float(np.mean((np.abs(r_) >= np.abs(q_)) & (np.abs(r_) >= np.abs(s_)))),
                     "q_sign_opposite_to_r": float(np.mean(q_ * r_ < 0)), "s_sign_opposite_to_r": float(np.mean(s_ * r_ < 0))}
    return {
        "task": "ptbxl_mi", "features": list(PTBXL_FEATURES), "n_features": len(PTBXL_FEATURES), "feature_units": unit,
        "feature_descriptions": text, "feature_train_p01_p50_p99": _percentiles(Xs["train"], PTBXL_FEATURES),
        "classes": MI_CLASSES, "mi_statements": {k: str(diag.loc[k, "description"]) for k in mi},
        "label_rule": "1 when scp_codes holds a statement whose diagnostic_class in scp_statements.csv is MI, at any "
                      "likelihood (the dataset's example_physionet.py; it reproduces the published 5,469 records)",
        "source": {"name": "PTB-XL 1.0.3 (PhysioNet, doi:10.13026/kfzx-aw45) for labels, patients and folds; PTB-XL+ "
                           "1.0.1 (doi:10.13026/g6h6-7g88) for the ECGdeli measurements; both CC BY 4.0"},
        "feature_rule": ptbxl_feature_rule.__doc__.split("\n\n")[0].replace("\n    ", " "),
        "feature_table": {"table": "features/ecgdeli_features.csv of PTB-XL+ 1.0.1", "toolbox": "ECGdeli 1.1 (MATLAB), run "
                          "by the dataset's authors; not rerun here", "statistic": "the median over the record's beats; "
                          "the table's _iqr and _count columns are not read",
                          "columns_in_table": 531, "median_columns": 177, "columns_read": len(PTBXL_FEATURES)},
        "qrs_amplitudes_in_training_records": qrs,
        "database_columns_read": list(PTBXL_DB_COLUMNS),
        "not_inputs": ["age", "sex", "height", "weight", "nurse", "site", "device", "recording_date", "report",
                       "heart_axis", "infarction_stadium1", "infarction_stadium2", "any scp statement",
                       "the Uni-G and 12SL feature tables and the 12SL statements of PTB-XL+"],
        "n_records": int(len(db)), "n_units": int(len(set(patient))), "left_out": {}, "n": int(len(db)), "split": per,
        "split_rule": "the dataset's patient-disjoint folds (strat_fold): 1-8 train, 9 dev, 10 test",
        "missing_fill": "the training median of the feature",
        "training_fitted_constants": {"missing_fill_median": dict(zip(PTBXL_FEATURES, med.tolist()))},
        "seed": SEED, "versions": {"numpy": np.__version__, "pandas": pd.__version__}}


PREPARE = {"ECG-01": prepare_mitbih_beat_type, "ECG-02": prepare_afdb_af_rhythm, "ECG-03": prepare_ptbxl_mi}
