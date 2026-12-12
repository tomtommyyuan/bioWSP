"""EEG: three questions asked of human scalp EEG, each answered from a fixed table of named signal measurements.

EEG-01  Sleep-EDF Expanded 1.0.0, sleep-cassette study (ODC-By 1.0): the sleep stage a technician gave each 30-second
        epoch (Rechtschaffen & Kales; stages 3 and 4 are one class, N3). Epochs scored "Movement time" or "?" are
        left out; every other epoch of every recording is an item. Inputs: 28 measurements of the Fpz-Cz and Pz-Oz
        EEG, the horizontal EOG and the chin-EMG envelope. Unit: the subject (both nights).
EEG-02  CHB-MIT Scalp EEG Database 1.0.0 (ODC-By 1.0): whether at least half of a 4-second window lies inside a
        seizure annotated in the chbNN-summary.txt files. Every window of every eligible file is an item. Inputs: 37
        across-channel summaries of the 18 bipolar channels. Unit: the patient (cases chb01 and chb21 are one
        person; case chb24, which has no subject record, is left out).
EEG-03  EEG Motor Movement/Imagery Dataset 1.0.0 (ODC-By 1.0), runs 4, 8 and 12: whether the volunteer imagined
        the left (T1) or the right fist (T2). Inputs: 48 mu- and beta-band powers of a surface Laplacian at nine
        sensorimotor sites, during imagery and relative to the two seconds before the cue. Unit: the subject.

The measurements are made by `_eeg_measure`, which opens no annotation; the annotations are read here, separately.
Inputs keep their physical units and nothing is fitted on a split. Units (persons) are ranked by
sha256("0:" + person id) and cut by rank (`split_counts`). Reading EDF files needs the `pyedflib` package.
"""
from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import _eeg_measure as sig
from . import fetch, raw

SEED = 0
SPLITS = ("train", "dev", "test")
PHYSIONET = "https://physionet.org/files"
SHA256SUMS = {  # sha256 of each release's own checksum list; every file fetched is checked against that list
    "eegmmidb/1.0.0": "7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208",
    "sleep-edfx/1.0.0": "1bc88e19e2e921f7851d7cf61e31ceb8f6d670211ca546a323e9db5a77525edf",
    "chbmit/1.0.0": "f1698efeb9fef887e55cedf6eda13386d9a888db663aec48b2aa194b7b753d2b",
}

MMI_MIN_RUN_S = 120.0                        # "two-minute runs": a shorter imagery run is not the documented format
MMI_CLASS = {"T1": 0, "T2": 1}               # runs 4, 8, 12: T1 = left fist, T2 = right fist
SLEEP_STAGES = ("Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4", "Sleep stage R",
                "Movement time", "Sleep stage ?")              # hypnogram code = index; -1 = no annotation
SLEEP_CLASS = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3, "Sleep stage 4": 3,
               "Sleep stage R": 4}           # Rechtschaffen & Kales stages 3 and 4 are one class
SLEEP_LEFT_OUT = {"Movement time": "scored as movement time", "Sleep stage ?": "not scored (?)"}
CHB_SAME_PERSON = {"chb21": "chb01"}         # "Case chb21 was obtained 1.5 years after case chb01, from the same female subject"
CHB_RESERVE = ("chb24",)                     # added later without a SUBJECT-INFO record: not part of the task
CHB_ICTAL_MIN_SHARE = 0.5                    # a window is ictal when at least half of it lies inside a seizure
WFDB_NOTE = 22                               # a text note in a WFDB annotation file


# ------------------------------------------------------------------------------------------------ downloads
def _sums(release: str, dest: Path) -> dict:
    """{path: sha256} of a PhysioNet release's SHA256SUMS.txt (fetched once, checked against its pinned digest)."""
    f = fetch(f"{PHYSIONET}/{release}/SHA256SUMS.txt", dest / "SHA256SUMS.txt", SHA256SUMS[release])
    return {ln.split(None, 1)[1].strip(): ln.split()[0] for ln in f.read_text().splitlines() if ln.strip()}


def physionet(release: str, names, dest: Path, jobs: int = 4) -> Path:
    """Files of a PhysioNet release -> `dest`, each checked against the release's SHA256SUMS.txt."""
    sums = _sums(release, dest)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda n: fetch(f"{PHYSIONET}/{release}/{n}", dest / n, sums[n]), names))
    return dest


def download_mmi() -> Path:
    """The imagery runs 4, 8 and 12 of the 109 volunteers, with their .event files (about 0.8 GB)."""
    names = [f"S{s:03d}/S{s:03d}R{r:02d}.edf{e}" for s in range(1, 110) for r in sig.MMI_RUNS for e in ("", ".event")]
    return physionet("eegmmidb/1.0.0", names, raw("eeg", "eegmmidb"))


def download_sleepedf() -> Path:
    """The sleep-cassette study: 153 recordings and their hypnograms (about 7.6 GB)."""
    d = raw("eeg", "sleep-edfx")
    return physionet("sleep-edfx/1.0.0", sorted(n for n in _sums("sleep-edfx/1.0.0", d) if n.startswith("sleep-cassette/")), d)


def download_chbmit() -> Path:
    """The record list, the subject table, the 24 seizure summaries and the EDF files of cases chb01 to chb23
    (about 45 GB)."""
    d = physionet("chbmit/1.0.0", ["RECORDS", "SUBJECT-INFO"], raw("eeg", "chbmit"))
    records = [ln.strip() for ln in (d / "RECORDS").read_text().splitlines() if ln.strip()]
    cases = sorted({r.split("/")[0] for r in records})
    edf = [r for r in records if r.split("/")[0] not in CHB_RESERVE]
    return physionet("chbmit/1.0.0", [f"{c}/{c}-summary.txt" for c in cases] + edf, d)


# ------------------------------------------------------------------------------------------------ annotations
def edf_annotations(path) -> list[tuple[float, float, str]]:
    """(onset s, duration s, text) of every annotation of an EDF+ file, in file order."""
    import pyedflib

    f = pyedflib.EdfReader(str(path))
    try:
        on, du, tx = f.readAnnotations()
        return [(float(o), float(d), str(t)) for o, d, t in zip(on, du, tx)]
    finally:
        f.close()


def edf_start(path) -> str:
    import pyedflib

    f = pyedflib.EdfReader(str(path))
    try:
        return f.getStartdatetime().isoformat()
    finally:
        f.close()


def wfdb_annotations(path) -> list[tuple[int, int, str]]:
    """(time in samples, annotation type, auxiliary text) of a WFDB (MIT format) annotation file.

    Each annotation is a 16-bit little-endian word: the top six bits are its type A, the low ten bits I the
    interval from the previous annotation. A = 59 (SKIP) is followed by a 32-bit interval, high word first; A = 63
    (AUX) by I bytes of text for the previous annotation, padded to an even count; A = 60, 61, 62 modify the
    previous annotation and move no time; A = 0 with I = 0 ends the file."""
    b = open(path, "rb").read()
    out: list = []
    t = i = 0
    while i + 1 < len(b):
        w = b[i] | (b[i + 1] << 8)
        i += 2
        a, v = w >> 10, w & 0x3FF
        if a == 0 and v == 0:
            break
        if a == 59:
            d = ((b[i] | (b[i + 1] << 8)) << 16) | (b[i + 2] | (b[i + 3] << 8))
            t += d - (1 << 32) if d >= 1 << 31 else d
            i += 4
        elif a in (60, 61, 62):
            continue
        elif a == 63:
            if out:
                out[-1] = (out[-1][0], out[-1][1], b[i: i + v].decode("latin-1"))
            i += v + (v & 1)
        else:
            t += v
            if a:
                out.append((t, a, ""))
    return out


def hypnogram_epochs(ann: list[tuple[float, float, str]]) -> np.ndarray:
    """Stage code of every 30-second epoch from the start of the recording (index into SLEEP_STAGES, -1 where no
    annotation covers the epoch). Annotations off the 30-second grid or with another text are ignored."""
    end = max((o + du for o, du, _ in ann), default=0.0)
    code = np.full(int(round(end / sig.SLEEP_EPOCH_S)), -1, dtype=np.int8)
    for o, du, t in ann:
        if t not in SLEEP_STAGES:
            continue
        if round(o) % sig.SLEEP_EPOCH_S or round(du) % sig.SLEEP_EPOCH_S or abs(o - round(o)) > 1e-6 or abs(du - round(du)) > 1e-6:
            continue
        a, b = int(round(o)) // sig.SLEEP_EPOCH_S, int(round(o + du)) // sig.SLEEP_EPOCH_S
        code[a:b] = SLEEP_STAGES.index(t)
    return code


def parse_summary(text: str) -> list[dict]:
    """The files of a chbNN-summary.txt in its order: name, declared number of seizures, and the (start, end) of
    each seizure in seconds from the start of the file."""
    files, cur = [], None
    for ln in text.splitlines():
        m = re.match(r"File Name:\s*(\S+)", ln)
        if m:
            cur = {"file": m.group(1), "declared": -1, "starts": [], "ends": []}
            files.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"Number of Seizures in File:\s*(\d+)", ln)
        if m:
            cur["declared"] = int(m.group(1))
        m = re.match(r"Seizure\s*(\d*)\s*(Start|End) Time:\s*(\d+)\s*seconds", ln)
        if m:
            cur[m.group(2).lower() + "s"].append(int(m.group(3)))
    for f in files:
        assert len(f["starts"]) == len(f["ends"]) == max(f["declared"], 0), f
        assert all(a < b for a, b in zip(f["starts"], f["ends"])), f
    return files


# ------------------------------------------------------------------------------------------------ shared
def split_counts(n: int) -> dict:
    """How many of n units go to each split."""
    r = lambda v: int(np.floor(v + 0.5))  # noqa: E731  (half up; Python's round() rounds halves to even)
    if n >= 250:
        dev = test = r(0.20 * n)
    elif n >= 100:
        test, dev = max(50, r(0.40 * n)), r(0.15 * n)
    else:
        test, dev = r(0.35 * n), r(0.15 * n)
    return {"train": n - dev - test, "dev": dev, "test": test}


def unit_rank(units) -> list[str]:
    return sorted({str(u) for u in units}, key=lambda u: hashlib.sha256(f"{SEED}:{u}".encode()).hexdigest())


def split_units(units) -> dict:
    """unit -> split. Units are ranked by sha256(f"{SEED}:{unit}") and cut by rank: train first, then dev, then test."""
    order = unit_rank(units)
    c = split_counts(len(order))
    return {u: ("train" if i < c["train"] else "dev" if i < c["train"] + c["dev"] else "test") for i, u in enumerate(order)}


SPLIT_RULE = ("persons ranked by the hexadecimal sha256 of '0:' + person id, ascending; the first n_train are train, "
              "the next n_dev dev, the rest test. With N persons: N >= 250: dev = test = round(0.20 N); "
              "100 <= N < 250: test = max(50, round(0.40 N)), dev = round(0.15 N); N < 100: test = round(0.35 N), "
              "dev = round(0.15 N); train is the rest; halves round up. No source here has an official test partition.")


def _support(y: np.ndarray, units: np.ndarray, classes: list[str]) -> dict:
    """Per class: how many items carry it and how many units hold at least one such item."""
    return {"items": {c: int((y == i).sum()) for i, c in enumerate(classes)},
            "units": {c: int(len(np.unique(units[y == i]))) for i, c in enumerate(classes)}}


def _percentiles(X: np.ndarray, names: list[str]) -> dict:
    return {f: [float(np.percentile(X[:, i], q)) for q in (1, 50, 99)] for i, f in enumerate(names)}


def _finish(out: Path, task: str, feats: list[dict], Xtr: np.ndarray, extra: dict) -> dict:
    names = [f["name"] for f in feats]
    (out / "features.txt").write_text("\n".join(names) + "\n")
    return {"task": task, "features": names, "n_features": len(names),
            "feature_units": {f["name"]: f["unit"] for f in feats},
            "feature_train_p01_p50_p99": _percentiles(Xtr, names), "seed": SEED, "split_rule": SPLIT_RULE,
            "training_fitted_constants": "none: no fill value, scale or threshold is fitted on any split",
            "versions": {"numpy": np.__version__}, **extra}


def _pool(fn, args: list, jobs: int) -> list:
    if jobs <= 1:
        return [fn(a) for a in args]
    from multiprocessing import Pool

    with Pool(jobs) as pool:
        return pool.map(fn, args, chunksize=1)


# ------------------------------------------------------------------------------------------------ EEG-03
MMI_CLASSES = ["left_fist", "right_fist"]
MMI_SITES = ("FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")
MMI_PAIRS = (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"))
MMI_BANDS = (("mu", "8 to 13 Hz"), ("beta", "13 to 30 Hz"))


def mmi_features() -> list[dict]:
    """The 48 inputs of EEG-03 in the order of `_eeg_measure.mmi_feature_names`."""
    f = [{"name": f"{b}_{s}_db", "what": f"{b} power at {s} during imagery", "unit": "dB re 1 uV^2"}
         for b, _ in MMI_BANDS for s in MMI_SITES]
    f += [{"name": f"{b}_{s}_erd_db", "what": f"{b} power at {s}, imagery minus the 2 s before the cue", "unit": "dB"}
          for b, _ in MMI_BANDS for s in MMI_SITES]
    f += [{"name": f"{b}_{l}_minus_{r}_db", "what": f"{b} power during imagery, {l} minus {r}", "unit": "dB"}
          for b, _ in MMI_BANDS for l, r in MMI_PAIRS]
    f += [{"name": f"{b}_{l}_minus_{r}_erd_db", "what": f"{b} change from before the cue, {l} minus {r}", "unit": "dB"}
          for b, _ in MMI_BANDS for l, r in MMI_PAIRS]
    return f


def mmi_truth(d: Path) -> tuple[list[tuple], dict, dict]:
    """(the cues of runs 4, 8 and 12: (subject, run, trial, onset s, cue s, rest before s), the times as text with
    four decimals; {(subject, run, trial): event code}; per file, what the eligibility rule reads)."""
    trials, code, files = [], {}, {}
    for s in range(1, 110):
        subject = f"S{s:03d}"
        for run in sig.MMI_RUNS:
            rel = f"{subject}/{subject}R{run:02d}.edf"
            path = d / rel
            h = sig.edf_header(str(path))
            ann = edf_annotations(path)
            fs = h["fs"][0]
            cue = [(o, du, t) for o, du, t in ann if t in ("T1", "T2")]
            rest_end = {round(o + du, 6): du for o, du, t in ann if t == "T0"}
            # the `.event` file of the record carries the same events as notes "Tn duration: x" at their sample
            ev = [(t, a.split()[0]) for t, typ, a in wfdb_annotations(str(path) + ".event")
                  if typ == WFDB_NOTE and a[:1] == "T"]
            when = [int(round(o * fs)) for o, _, _ in ann]
            same_times = when == [t for t, _ in ev]                       # event times only: no code is compared
            alternates = all(a[2] == "T0" and b[2] in ("T1", "T2") for a, b in zip(ann[0::2], ann[1::2])) and len(ann) % 2 == 0
            for k, (o, du, t) in enumerate(cue):
                trials.append((subject, run, k, f"{o:.4f}", f"{du:.4f}", f"{rest_end.get(round(o, 6), 0.0):.4f}"))
                code[(subject, run, k)] = t
            files[rel] = {"duration_s": h["duration_s"], "alternates_rest_cue": int(alternates),
                          "event_file_times_agree": int(same_times)}
    return trials, code, files


def prepare_eegmmi_left_right(out: Path) -> dict:
    d = download_mmi()
    feats = mmi_features()
    names = sig.mmi_feature_names()
    assert names == [f["name"] for f in feats]
    trials, code, ft = mmi_truth(d)
    by_file: dict = {}
    for r in trials:
        by_file.setdefault((r[0], int(r[1])), []).append((int(r[2]), float(r[3])))
    Xl, key, reason = [], [], {}
    for (subject, run), tr in sorted(by_file.items()):
        rel = f"{subject}/{subject}R{run:02d}.edf"
        m = sig.measure_mmi_file(str(d / rel), tr)
        reason[rel] = m["reason"]
        Xl += m["X"]
        key += [(subject, run, t) for t in m["trial"]]
    z = {"X": np.asarray(Xl, dtype=np.float32), "subject": np.array([k[0] for k in key]),
         "run": np.array([k[1] for k in key], dtype=np.int16), "trial": np.array([k[2] for k in key], dtype=np.int16)}
    subjects = sorted({f.split("/")[0] for f in ft})
    excluded = {}
    for s in subjects:                                           # the eligibility rule: file format only, no label
        why = []
        for run in sig.MMI_RUNS:
            f = f"{s}/{s}R{run:02d}.edf"
            if reason[f]:
                why.append(f"run {run}: {reason[f]}")
            elif float(ft[f]["duration_s"]) < MMI_MIN_RUN_S:
                why.append(f"run {run}: {float(ft[f]['duration_s']):g} s long, documented as a two-minute run")
            elif not (int(ft[f]["alternates_rest_cue"]) and int(ft[f]["event_file_times_agree"])):
                why.append(f"run {run}: the annotation signal and the record's .event file, documented as identical, "
                           f"do not list the same events at the same samples")
        if why:
            excluded[s] = "; ".join(why)
    eligible = set(subjects) - set(excluded)
    timing = {(r[0], int(r[1]), int(r[2])): (float(r[4]), float(r[5])) for r in trials}
    key = list(zip([str(s) for s in z["subject"]], z["run"].tolist(), z["trial"].tolist()))
    task_end, base = sig.MMI_TASK_WINDOW[1], -sig.MMI_BASE_WINDOW[0]
    fits = np.array([timing[k][0] >= task_end and timing[k][1] >= base for k in key])   # windows inside cue and rest
    elig = np.array([k[0] in eligible for k in key])
    listed = [k for k in timing if k[0] in eligible]
    keep = elig & fits
    X = z["X"][keep]
    y = np.array([MMI_CLASS[code[k]] for k, ok in zip(key, keep) if ok], dtype=np.int64)
    subj = np.array([k[0] for k, ok in zip(key, keep) if ok])
    run = np.array([k[1] for k, ok in zip(key, keep) if ok], dtype=np.int16)
    trial = np.array([k[2] for k, ok in zip(key, keep) if ok], dtype=np.int16)
    where = split_units(sorted(eligible))
    part = np.array([where[s] for s in subj])
    per = {}
    for sp in SPLITS:
        k = part == sp
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=y[k], subject=subj[k], run=run[k], trial=trial[k])
        n_per = np.unique(subj[k], return_counts=True)[1]
        per[sp] = {"n": int(k.sum()), "units": int(len(n_per)), "trials_per_unit_min_max": [int(n_per.min()), int(n_per.max())],
                   "classes": _support(y[k], subj[k], MMI_CLASSES)}
    return _finish(out, "eegmmi_left_right", feats, X[part == "train"], {
        "source": {"name": "EEG Motor Movement/Imagery Dataset 1.0.0 (PhysioNet eegmmidb, doi:10.13026/C28G6P; Schalk et "
                           "al. 2004, BCI2000): 109 volunteers, 64 channels, 160 Hz; runs 4, 8 and 12 (imagined left or "
                           "right fist) only",
                   "terms": "Open Data Commons Attribution License v1.0"},
        "classes": MMI_CLASSES, "label": "the event code of the cue in the EDF+ annotation signal: T1 = left fist (0), "
                                         "T2 = right fist (1); the .event file of each record agrees for every kept file",
        "unit": "subject", "n_subjects_in_source": len(subjects), "n_units": len(eligible), "n": int(keep.sum()),
        "split": per, "split_counts": split_counts(len(eligible)),
        "left_out": {"subjects whose imagery runs are not in the documented format": excluded,
                     "trials of eligible subjects that were not measured (a window leaves the recording)":
                         int(len(listed) - int(elig.sum())),
                     "trials whose windows do not fit inside their cue and the rest before it": int((elig & ~fits).sum())},
        "eligibility_rule": "a subject is used when each of runs 4, 8 and 12 has the 64 documented channels at 160 Hz "
                            "in microvolts, lasts at least 120 s, alternates rest and cue events, and has an .event "
                            "file that lists the same events at the same samples as the annotation signal (times "
                            "only; no event code enters the rule)",
        "trial": {"cue": "the onset of a T1 or T2 event", "task_window_s": list(sig.MMI_TASK_WINDOW),
                  "baseline_window_s": list(sig.MMI_BASE_WINDOW), "sites": list(MMI_SITES),
                  "bands_hz": {b: [lo, hi] for b, lo, hi in sig.MMI_BANDS}}})


# ------------------------------------------------------------------------------------------------ EEG-01
SLEEP_CLASSES = ["W", "N1", "N2", "N3", "REM"]
SLEEP_BANDS = (("delta", "0.5 to 4 Hz"), ("theta", "4 to 8 Hz"), ("alpha", "8 to 12 Hz"), ("sigma", "12 to 16 Hz"),
               ("beta", "16 to 30 Hz"))
SLEEP_CH = (("fpz", "Fpz-Cz"), ("pz", "Pz-Oz"))


def sleep_features() -> list[dict]:
    """The 28 inputs of EEG-01 in the order of `_eeg_measure.sleep_feature_names`."""
    f = []
    for ch, name in SLEEP_CH:
        f += [{"name": f"{ch}_{b}_db", "what": f"{b} power of the {name} EEG", "unit": "dB re 1 uV^2"} for b, _ in SLEEP_BANDS]
        f += [{"name": f"{ch}_{b}_share", "what": f"{b} share of the 0.5 to 30 Hz power of the {name} EEG", "unit": "fraction"}
              for b, _ in SLEEP_BANDS]
    return f + [
        {"name": "fpz_slow_wave_share", "what": "share of the epoch inside slow waves of the Fpz-Cz EEG", "unit": "fraction"},
        {"name": "pz_slow_wave_share", "what": "share of the epoch inside slow waves of the Pz-Oz EEG", "unit": "fraction"},
        {"name": "eog_db", "what": "variance of the horizontal EOG", "unit": "dB re 1 uV^2"},
        {"name": "eog_mobility_hz", "what": "Hjorth mobility of the horizontal EOG", "unit": "Hz"},
        {"name": "eog_kurtosis", "what": "excess kurtosis of the EOG samples of the epoch", "unit": "-"},
        {"name": "emg_uv", "what": "median of the chin-EMG envelope over the epoch", "unit": "uV rms"},
        {"name": "emg_rel_uv", "what": "that median minus the recording's median epoch", "unit": "uV rms"},
        {"name": "emg_max_rel_uv", "what": "largest chin-EMG envelope value of the epoch minus the recording's median epoch",
         "unit": "uV rms"}]


def sleep_truth(d: Path) -> tuple[list[str], list[np.ndarray]]:
    """(the recordings in order of their key, the hypnogram code of every 30-second epoch of each)."""
    names = sorted(os.listdir(d / "sleep-cassette"))
    psg = {n[:6]: n for n in names if n.endswith("-PSG.edf")}                  # SC4ssN -> file
    hyp = {n[:6]: n for n in names if n.endswith("-Hypnogram.edf")}
    assert sorted(psg) == sorted(hyp), "a recording without a hypnogram, or a hypnogram without a recording"
    recs, stages = [], []
    for key in sorted(psg):
        hp, pp = d / "sleep-cassette" / hyp[key], d / "sleep-cassette" / psg[key]
        assert edf_start(pp) == edf_start(hp), f"{psg[key]}: the hypnogram starts at another time"
        recs.append(psg[key].split("-")[0])
        stages.append(hypnogram_epochs(edf_annotations(hp)))
    return recs, stages


def prepare_sleepedf_stage(out: Path, jobs: int = 3) -> dict:
    d = download_sleepedf()
    feats = sleep_features()
    assert sig.sleep_feature_names() == [f["name"] for f in feats]
    recs, hypnograms = sleep_truth(d)
    psg = sorted(n for n in os.listdir(d / "sleep-cassette") if n.endswith("-PSG.edf"))
    fm = dict(zip([n.split("-")[0] for n in psg],
                  _pool(sig.measure_sleep_recording, [str(d / "sleep-cassette" / n) for n in psg], jobs)))
    assert sorted(fm) == sorted(recs)
    # class of each stage code; -1, -2: the two stages that are left out; the last entry (code -1): no annotation
    cls = np.array([SLEEP_CLASS[s] if s in SLEEP_CLASS else -1 - list(SLEEP_LEFT_OUT).index(s) for s in SLEEP_STAGES] + [-9])
    where = split_units([r[:5] for r in recs])                   # SC4ss: the subject; both nights go with it
    X, y, subj, rec_of, epoch = [], [], [], [], []
    left = {sp: {v: 0 for v in SLEEP_LEFT_OUT.values()} | {"no annotation covers the epoch": 0,
                                                             "hypnogram epochs after the end of the recording": 0,
                                                             "recording epochs after the end of the hypnogram": 0}
            for sp in SPLITS}
    not_measured, beyond = {}, {s: 0 for s in SLEEP_STAGES}
    fills = dict.fromkeys(("fpz_flat_epochs", "pz_flat_epochs", "eog_flat_epochs"), 0)
    for rec, st in zip(recs, hypnograms):
        if fm[rec]["reason"]:
            not_measured[rec] = fm[rec]["reason"]
            continue
        Xr = fm[rec]["X"]
        for k in fills:
            fills[k] += fm[rec]["fills"][k]
        n, sp = min(len(Xr), len(st)), where[rec[:5]]
        left[sp]["hypnogram epochs after the end of the recording"] += len(st) - n
        for c in st[n:]:
            beyond[SLEEP_STAGES[c]] += 1
        left[sp]["recording epochs after the end of the hypnogram"] += len(Xr) - n
        c = cls[st[:n]]                                          # -1 indexes the last entry: no annotation
        for j, v in enumerate(SLEEP_LEFT_OUT.values()):
            left[sp][v] += int((c == -1 - j).sum())
        left[sp]["no annotation covers the epoch"] += int((c == -9).sum())
        k = c >= 0
        X.append(Xr[:n][k]); y.append(c[k]); epoch.append(np.flatnonzero(k).astype(np.int32))
        subj.append(np.full(int(k.sum()), rec[:5])); rec_of.append(np.full(int(k.sum()), rec))
    X, y = np.concatenate(X), np.concatenate(y).astype(np.int64)
    subj, rec_of, epoch = np.concatenate(subj), np.concatenate(rec_of), np.concatenate(epoch)
    assert np.isfinite(X).all()
    part = np.array([where[s] for s in subj])
    per = {}
    for sp in SPLITS:
        k = part == sp
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=y[k], subject=subj[k], recording=rec_of[k], epoch=epoch[k])
        per[sp] = {"n": int(k.sum()), "units": len(set(subj[k])), "recordings": int(len(set(rec_of[k]))),
                   "classes": _support(y[k], subj[k], SLEEP_CLASSES), "wake_share": float((y[k] == 0).mean()),
                   "hours": float(k.sum() * 30 / 3600), "left_out": left[sp]}
    return _finish(out, "sleepedf_stage", feats, X[part == "train"], {
        "source": {"name": "Sleep-EDF Expanded 1.0.0 (PhysioNet sleep-edfx, doi:10.13026/C2X676; Kemp et al. 2000), the "
                           "sleep-cassette study: 153 recordings of healthy adults aged 25 to 101 with hypnograms scored "
                           "by the 1968 Rechtschaffen and Kales manual. The sleep-telemetry (temazepam) study is not used.",
                   "terms": "Open Data Commons Attribution License v1.0"},
        "classes": SLEEP_CLASSES,
        "label": {s: (SLEEP_CLASSES[c] if c >= 0 else "left out") for s, c in zip(SLEEP_STAGES, cls.tolist())},
        "unit": "subject", "n_recordings": len(recs) - len(not_measured), "n_units": len(where), "n": int(len(y)),
        "split": per, "split_counts": split_counts(len(where)),
        "left_out": {"recordings that could not be measured": not_measured,
                     "epochs": {v: int(sum(left[sp][v] for sp in SPLITS)) for v in left["train"]},
                     "hypnogram epochs after the end of the recording, by stage": {k: v for k, v in beyond.items() if v}},
        "epoch": {"seconds": 30, "grid": "consecutive from the first sample of the recording, as the hypnogram's",
                  "selection": "every epoch with one of the five stages; nothing is cropped around sleep"},
        "fills": fills})


# ------------------------------------------------------------------------------------------------ EEG-02
CHB_CLASSES = ["non_ictal", "ictal"]
CHB_AMPLITUDE = (("line_length", "line length", "dB re 1 uV/s"), ("rms", "RMS amplitude", "dB re 1 uV"),
                 ("delta", "delta power (0.5 to 4 Hz)", "dB re 1 uV^2"), ("theta", "theta power (4 to 8 Hz)", "dB re 1 uV^2"),
                 ("alpha", "alpha power (8 to 13 Hz)", "dB re 1 uV^2"), ("beta", "beta power (13 to 30 Hz)", "dB re 1 uV^2"),
                 ("gamma", "gamma power (30 to 45 Hz)", "dB re 1 uV^2"))
CHB_SHAPE = (("mobility", "_hz", "Hjorth mobility", "Hz"), ("complexity", "", "Hjorth complexity", "-"),
             ("entropy", "", "spectral entropy (0.5 to 45 Hz)", "0 to 1"))
CHB_HOW = {"mean": "mean over the channels", "max": "largest over the channels", "min": "smallest over the channels"}


def chb_features() -> list[dict]:
    """The 37 inputs of EEG-02 in the order of `_eeg_measure.chb_feature_names`."""
    f = [{"name": f"{m}_{s}_db", "what": f"{what}, {CHB_HOW[s]}", "unit": unit}
         for m, what, unit in CHB_AMPLITUDE for s in ("mean", "max")]
    f += [{"name": f"{m}_{s}_rel_db", "what": f"{what}, {CHB_HOW[s]}, minus the file's median window", "unit": "dB"}
          for m, what, _ in CHB_AMPLITUDE for s in ("mean", "max")]
    return f + [{"name": f"{m}_{s}{suffix}", "what": f"{what}, {CHB_HOW[s]}", "unit": unit}
                for m, suffix, what, unit in CHB_SHAPE for s in ("mean", "min", "max")]


def chb_truth(d: Path) -> tuple[list[str], dict, set]:
    """(the EDF files of RECORDS in order, {file: [(start s, end s) of each seizure]}, the files named in their
    case's summary)."""
    records = [ln.strip() for ln in (d / "RECORDS").read_text().splitlines() if ln.strip()]
    seizures, in_summary = {}, set()
    for case in sorted({r.split("/")[0] for r in records}):
        text = (d / case / f"{case}-summary.txt").read_text(encoding="utf-8", errors="replace")
        summ = {f["file"]: f for f in parse_summary(text)}
        for rel in [r for r in records if r.startswith(case + "/")]:
            s = summ.get(rel.split("/")[1])
            if s is not None:
                in_summary.add(rel)
                if s["starts"]:
                    seizures[rel] = [(float(a), float(b)) for a, b in zip(s["starts"], s["ends"])]
        unknown = sorted(set(summ) - {r.split("/")[1] for r in records})
        assert not unknown, f"{case}: the summary names files that are not in RECORDS: {unknown}"
    return [r for r in records if r.endswith(".edf")], seizures, in_summary


def ictal_fraction(n_windows: int, window_s: float, seizures: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(share of each window that lies inside a seizure, index of the seizure that covers most of it or -1).
    Window k covers [k * window_s, (k + 1) * window_s) seconds from the start of the file; a seizure covers
    [start, end)."""
    a = np.arange(n_windows) * float(window_s)
    frac, best, which = np.zeros(n_windows), np.zeros(n_windows), np.full(n_windows, -1, dtype=np.int32)
    for j, (s, e) in enumerate(seizures):
        ov = np.clip(np.minimum(a + window_s, e) - np.maximum(a, s), 0.0, None) / window_s
        which = np.where(ov > best, j, which)
        best = np.maximum(best, ov)
        frac += ov
    return np.minimum(frac, 1.0), which


def prepare_chbmit_ictal(out: Path, jobs: int = 3) -> dict:
    d = download_chbmit()
    feats = chb_features()
    assert sig.chb_feature_names() == [f["name"] for f in feats]
    W = float(sig.CHB_WINDOW_S)
    files, seiz, in_summary = chb_truth(d)
    info = {ln.split()[0]: dict(zip(("case", "sex", "age_years"), ln.split()))
            for ln in (d / "SUBJECT-INFO").read_text().splitlines() if ln.startswith("chb")}
    person = lambda case: CHB_SAME_PERSON.get(case, case)  # noqa: E731
    todo = [f for f in files if f.split("/")[0] not in CHB_RESERVE]
    fm = dict(zip(todo, _pool(sig.measure_chb_file, [str(d / f) for f in todo], jobs)))
    X, frac, sid, pat, fidx, win, names = [], [], [], [], [], [], []
    not_measured, reserve, seizure_table, beyond = {}, [], [], 0
    for f in files:
        case = f.split("/")[0]
        if case in CHB_RESERVE:
            reserve.append({"file": f, "seizures": len(seiz.get(f, []))})
            continue
        r = fm[f]
        if r["reason"]:
            not_measured[f] = {"reason": r["reason"], "seizures": len(seiz.get(f, []))}
            continue
        assert f in in_summary, f"{f} is not in its case's summary: its seizures are not known"
        Xf = r["X"]
        n = len(Xf)
        fr, which = ictal_fraction(n, W, seiz.get(f, []))
        base = len(seizure_table)
        for j, (s, e) in enumerate(seiz.get(f, [])):
            beyond += int(e > n * W)
            seizure_table.append({"person": person(case), "file": f, "start_s": s, "end_s": e,
                                  "windows_touched": int((which == j).sum()),
                                  "windows_ictal": int(((which == j) & (fr >= CHB_ICTAL_MIN_SHARE)).sum())})
        X.append(Xf); frac.append(fr.astype(np.float32)); sid.append(np.where(which >= 0, which + base, -1).astype(np.int32))
        pat.append(np.full(n, person(case))); fidx.append(np.full(n, len(names), dtype=np.int32))
        win.append(np.arange(n, dtype=np.int32)); names.append(f)
    X, frac, sid = np.concatenate(X), np.concatenate(frac), np.concatenate(sid)
    pat, fidx, win, names = np.concatenate(pat), np.concatenate(fidx), np.concatenate(win), np.array(names)
    assert np.isfinite(X).all()
    y = (frac >= CHB_ICTAL_MIN_SHARE).astype(np.int64)
    where = split_units(sorted(set(pat)))
    part = np.array([where[p] for p in pat])
    per, people = {}, {}
    for p in sorted(where):
        k = pat == p
        cases = sorted(c for c in info if person(c) == p)
        mine = [s for s in seizure_table if s["person"] == p]
        people[p] = {"split": where[p], "cases": cases, "sex": info[cases[0]]["sex"],
                     "age_years": [float(info[c]["age_years"]) for c in cases],
                     "files": int(len(set(fidx[k]))), "hours": float(k.sum() * W / 3600), "windows": int(k.sum()),
                     "seizures": len(mine), "ictal_windows": int(y[k].sum()),
                     "seizure_seconds": float(sum(s["end_s"] - s["start_s"] for s in mine))}
    for sp in SPLITS:
        k = part == sp
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=y[k], patient=pat[k], file_index=fidx[k], window=win[k],
                            ictal_fraction=frac[k], seizure=sid[k], files=names)
        mine = [s for s in seizure_table if where[s["person"]] == sp]
        edge = (frac[k] > 0) & (frac[k] < 1)
        per[sp] = {"n": int(k.sum()), "units": int(len(set(pat[k]))), "files": int(len(set(fidx[k]))),
                   "hours": float(k.sum() * W / 3600), "classes": _support(y[k], pat[k], CHB_CLASSES),
                   "prevalence": float(y[k].mean()), "seizures": len(mine),
                   "seizures_with_an_ictal_window": int(sum(s["windows_ictal"] > 0 for s in mine)),
                   "windows_straddling_a_seizure_boundary": int(edge.sum()),
                   "of_which_labelled_ictal": int((edge & (frac[k] >= CHB_ICTAL_MIN_SHARE)).sum())}
    # the seizures that the `seizure` index of every split points into (for event-level scores; not a split)
    np.savez_compressed(out / "seizures.npz", **{k: np.array([s[c] for s in seizure_table]) for k, c in
                                                 (("patient", "person"), ("edf", "file"), ("start_s", "start_s"),
                                                  ("end_s", "end_s"))})
    measured = [fm[f] for f in todo if not fm[f]["reason"]]
    return _finish(out, "chbmit_ictal", feats, X[part == "train"], {
        "source": {"name": "CHB-MIT Scalp EEG Database 1.0.0 (PhysioNet chbmit, doi:10.13026/C2K01R; Guttag 2010; Shoeb and "
                           "Guttag 2010): scalp EEG of 22 children and young adults with intractable seizures (23 cases, "
                           "chb01 to chb23), 256 Hz, bipolar 10-20 montage; seizure times from the chbNN-summary.txt files",
                   "terms": "Open Data Commons Attribution License v1.0"},
        "classes": CHB_CLASSES, "label": f"1 when at least {CHB_ICTAL_MIN_SHARE:g} of the {W:g}-second window lies between "
                                         f"the annotated start and end of a seizure",
        "unit": "patient", "identities_merged": CHB_SAME_PERSON, "n_cases": len(info),
        "n_units": len(where), "n": int(len(y)), "split": per, "split_counts": split_counts(len(where)),
        "people": people, "seizures_annotated": len(seizure_table),
        "seizures_ending_after_their_file": beyond,
        "left_out": {"files that could not be measured": not_measured,
                     "reserve": {"cases": list(CHB_RESERVE), "why": "no record in SUBJECT-INFO; its summary lists only "
                                 "part of its files", "files": reserve}},
        "window": {"seconds": W, "grid": "consecutive and non-overlapping from the first sample of each file; a shorter "
                                         "remainder at the end of a file is not a window",
                   "channels": list(sig.CHB_PAIRS), "subsampling": "none, in any split"},
        "montage": {m: sum(1 for r in fm.values() if r["montage"] == m) for m in sorted({r["montage"] for r in fm.values()})},
        "flat": {"windows_with_a_flat_channel": int(sum(r["windows_with_flat_channel"] for r in measured)),
                 "windows_all_flat": int(sum(r["windows_all_flat"] for r in measured))}})


PREPARE = {"EEG-01": prepare_sleepedf_stage, "EEG-02": prepare_chbmit_ictal, "EEG-03": prepare_eegmmi_left_right}
