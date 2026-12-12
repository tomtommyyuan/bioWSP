"""PCG-01: a heart murmur at one paediatric screening visit, from phonocardiogram summaries (CirCor DigiScope).

Source: "The CirCor DigiScope Phonocardiogram Dataset" (PhysioNet, v1.0.3, ODC-By 1.0): the training registry
(one row per visit, with the researchers' murmur label) and every visit's 4 kHz recordings.

One item is one visit with a Present / Absent murmur label (Unknown is excluded). Visits of the same person are
joined through the registry's `Additional ID` into one independent unit, and the split is a hash rank of the units.
Each recording is band-passed (20-800 Hz) and summarised by nine numbers (band power fractions, spectral entropy,
zero crossings, envelope variation and periodicity); a visit's value per auscultation site (AV, PV, TV, MV) is the
median over that site's recordings, with a 0/1 mask for whether the site was recorded at all. Features are then
imputed and z-scored with training statistics.
"""
from __future__ import annotations

import re
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._unit_splits import Union, checksums, encode_parts, fetch_many, require, split_groups, unique
from ._tables import write_splits

URL = "https://physionet.org/files/circor-heart-sound/1.0.3/"
REGISTRY = {"training_data.csv": "ed10e63a2079639d475f72473d0ca1cee49fa82ea7c23fff9c6c6e8b0621d205",
            "RECORDS": "953b0da03a23abb43aba4151088f6dbe97b8805a61f1622c01dc929f14fd167d",
            "SHA256SUMS.txt": "9724d3f0fc2fb65edfa29fe22ea7a9f3aceda96d5fd94b649ff8e52b53b2e50c"}
SITES = ("AV", "PV", "TV", "MV")
CLASSES = ["murmur_absent", "murmur_present"]


def registry(folder: Path):
    """(visit ids, labels, person ids, split, {visit: [(site, record)]}) of the visits with a known label."""
    d = pd.read_csv(folder / "training_data.csv", dtype=str, keep_default_na=False)
    ids = unique(d["Patient ID"], "PCG visit")
    u = Union(ids)
    for i, other in zip(ids, d["Additional ID"], strict=True):
        if other not in ("", "nan"):
            require(bool(re.fullmatch(r"\d+(?:\.0)?", other)), "noninteger Additional ID")
            other = other.removesuffix(".0")
            require(other in u.parent, "Additional ID absent from registry")
            u.merge(i, other)
    require(set(d.Murmur) == {"Present", "Absent", "Unknown"}, "unexpected murmur class")
    records = (folder / "RECORDS").read_text().splitlines()
    unique(records, "waveform record")
    sums = checksums(folder / "SHA256SUMS.txt")
    by = defaultdict(list)
    for rec in records:
        match = re.fullmatch(r"training_data/(\d+)_(AV|PV|TV|MV|Phc)(?:_\d+)?", rec)
        require(match is not None, f"unsupported recording name: {rec}")
        require(match[1] in u.parent and rec + ".wav" in sums, "record without label/checksum")
        by[match[1]].append((match[2], rec))
    require(set(by) == set(ids), "visits without recordings")
    use = d.Murmur.ne("Unknown")
    chosen = d.loc[use, "Patient ID"].tolist()
    groups = [u.find(i) for i in chosen]
    return (chosen, d.loc[use, "Murmur"].eq("Present").to_numpy(int), groups,
            split_groups(groups, task="PCG-01"), dict(by), sums)


def recording_features(path: Path) -> dict:
    """Nine summaries of one mono 16-bit 4 kHz recording."""
    from scipy import signal

    with wave.open(str(path), "rb") as f:
        require(f.getnchannels() == 1 and f.getsampwidth() == 2 and f.getframerate() == 4000,
                "expects mono 16-bit PCM at 4 kHz")
        a = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float) / 32768
    require(len(a) >= 8000 and np.std(a) > 0, "short/constant waveform")
    a = signal.sosfiltfilt(signal.butter(4, [20, 800], btype="bandpass", fs=4000, output="sos"), a)
    f, p = signal.welch(a, fs=4000, nperseg=1024, noverlap=512)
    use = (f >= 20) & (f < 800)
    total = p[use].sum()
    require(total > 0, "no in-band power")
    out = {f"power_fraction_{lo}_{hi}_hz": p[(f >= lo) & (f < hi)].sum() / total
           for lo, hi in [(20, 60), (60, 120), (120, 200), (200, 400), (400, 800)]}
    prob = p[use] / total
    out["spectral_entropy_20_800_hz"] = -np.sum(prob * np.log(np.maximum(prob, 1e-300))) / np.log(len(prob))
    out["zero_crossings_per_second"] = np.mean(np.diff(np.signbit(a))) * 4000
    frames = a[:len(a) // 40 * 40].reshape(-1, 40)           # 10 ms frames
    env = np.sqrt(np.mean(frames ** 2, axis=1))
    out["envelope_coefficient_of_variation"] = env.std() / max(env.mean(), 1e-12)
    env -= env.mean()
    ac = signal.correlate(env, env, mode="full", method="fft")[len(env) - 1:]
    out["envelope_autocorrelation_0p25_1p5_s"] = max(ac[25:151]) / max(ac[0], 1e-12)
    return {k: float(v) for k, v in out.items()}


def visit_features(recordings, folder: Path) -> dict:
    """Per site: whether it was recorded, and the median of each summary over its recordings."""
    bysite = defaultdict(list)
    for site, rec in recordings:
        if site in SITES:
            bysite[site].append(recording_features(folder / (rec + ".wav")))
    require(bool(bysite), "visit without standard-site audio")
    keys = sorted(next(iter(bysite.values()))[0])
    out = {}
    for site in SITES:
        out[site + "__recorded_mask"] = float(site in bysite)
        for key in keys:
            out[site + "__" + key] = float(np.median([r[key] for r in bysite[site]])) if site in bysite else np.nan
    return out


def prepare_pcg01(out: Path) -> dict:
    folder = raw("circor")
    for name, sha in REGISTRY.items():
        fetch(URL + name, folder / name, sha)
    ids, y, groups, split, recordings, sums = registry(folder)
    fetch_many((URL + rec + ".wav", folder / (rec + ".wav"), sums[rec + ".wav"])
               for i in ids for site, rec in recordings[i] if site in SITES)
    frame = pd.DataFrame([visit_features(recordings[i], folder) for i in ids])
    parts, names = encode_parts(frame.to_numpy(float), y, ids, groups, split, frame.columns.tolist(),
                                log_nonnegative=False)
    return {"unit": "person; an item is one visit"} | write_splits(out, parts, names, classes=CLASSES)


PREPARE = {"PCG-01": prepare_pcg01}
