"""3DG-02: is a 5 kb bin a strong insulation boundary, from CTCF / cohesin occupancy around it (GM12878, hg19).

Sources (all public):
- labels: the Rao et al. 2014 GM12878 in-situ Hi-C map as a 5 kb balanced Cooler (4DN Hi-C bootcamp; 2.1 GB);
- inputs: ENCODE GM12878 CTCF (ENCFF710VEH) and RAD21 (ENCFF753RGL) optimal IDR narrowPeaks, and the CTCF motif
  scan of the CTCF peaks that 3DG-01 uses (JASPAR MA0139.1 on the UCSC hg19 sequence, 948 MB; see `hic.py`).

Labels, per autosome: the insulation score of a bin is the balanced mean of the 100 kb diamond (20 bins either
side, the two nearest diagonals excluded) when at least 90% of its pixels have valid balancing weights and it holds
at least 100 raw contacts, as log2 of its ratio to the chromosome median. A minimum with prominence >= 1 (scipy
find_peaks on the negated score, window 81 bins, per callable run) is a positive; a bin with score >= 0 that is
more than 50 kb from every minimum of prominence >= 0.1 is a negative; everything else is excluded, as is any bin
within 40 bins of a chromosome end.

Inputs: CTCF and RAD21 peak density (per kb) and summed signal within 25 kb and 100 kb of the bin centre (a peak
counts by its summit), and the density of CTCF motif hits. Nothing measured from Hi-C is an input. The unit is the
chromosome; the split is fixed by chromosome.
"""
from __future__ import annotations

import gzip
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._tables import write_splits

SOURCES = {
    "cool": ("https://s3.amazonaws.com/4dn-dcic-public/hic-data-analysis-bootcamp/"
             "Rao2014-GM12878-MboI-allreps-filtered.5kb.cool",
             "0cc346562b64d387db06650dd7a96dc7c49fdd7ef645124f7630921afdb23a86"),
    "ctcf": ("https://www.encodeproject.org/files/ENCFF710VEH/@@download/ENCFF710VEH.bed.gz",
             "fc25614c74e88c38ef2b49da95a291dfe5f253eb16f69a50c33389da1655f11f"),
    "rad21": ("https://www.encodeproject.org/files/ENCFF753RGL/@@download/ENCFF753RGL.bed.gz",
              "b443def2149deb0edef3e7d2562cbe64f5dee1914f4b1487ac6078b3d76ca32f"),
    "jaspar": ("https://jaspar.elixir.no/api/v1/matrix/MA0139.1.jaspar",
               "620a615d5b2c106e80c2e2cb41fac72c0d516e1c186c54e61295e5752dcebd83"),
}
AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))
SPLIT_OF = ({c: "train" for c in ("1", "4", "5", "7", "9", "10", "11", "13", "14", "15", "17", "19", "20")}
            | {c: "dev" for c in ("3", "8", "16", "21")} | {c: "test" for c in ("2", "6", "12", "18", "22")})
BIN = 5000
WINDOWS = (25_000, 100_000)
BUFFER_BINS = 40          # the 81-bin prominence window: the largest label or feature window
MARKS = ("ctcf", "rad21")
FEATURES = ([f"{m}_{stat}_{w // 1000}kb" for m in MARKS for w in WINDOWS for stat in ("peak_density", "signal_sum")]
            + [f"ctcf_motif_density_{w // 1000}kb" for w in WINDOWS])
CLASSES = ["not_a_boundary", "strong_boundary"]


def _source(key: str) -> Path:
    url, sha = SOURCES[key]
    return fetch(url, raw("tad_boundaries", url.rsplit("/", 1)[1]), sha)


# ------------------------------------------------------------------------------------------------------- labels
def contacts(cool: Path, chromosome: str) -> dict:
    """One chromosome's cis pixels (bin ids relative to its first bin), balancing weights and bin starts."""
    import h5py

    with h5py.File(cool, "r") as f:
        if int(f.attrs["bin-size"]) != BIN or f.attrs["genome-assembly"] != "hg19":
            raise ValueError("unexpected resolution/build")
        names = [x.decode() for x in f["chroms/name"][:]]
        i = names.index(chromosome)
        lo, hi = map(int, f["indexes/chrom_offset"][i:i + 2])
        offsets = f["indexes/bin1_offset"]
        pl, ph = int(offsets[lo]), int(offsets[hi])
        b1 = f["pixels/bin1_id"][pl:ph] - lo
        b2 = f["pixels/bin2_id"][pl:ph] - lo
        count = f["pixels/count"][pl:ph]
        keep = (b2 >= 0) & (b2 < hi - lo)
        return {"bin1": b1[keep], "bin2": b2[keep], "count": count[keep],
                "weight": f["bins/weight"][lo:hi], "start": f["bins/start"][lo:hi]}


def insulation(z: dict) -> pd.DataFrame:
    """Per bin: start, insulation_log2, prominence, valid_pixel_fraction, raw_diamond_counts, label (1 / 0 / -1)."""
    from scipy import sparse
    from scipy.signal import find_peaks

    n, w, k = len(z["start"]), z["weight"], 20
    a = sparse.csr_matrix((z["count"], (z["bin1"], z["bin2"])), shape=(n, n))
    means, counts, fractions = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    finite = np.isfinite(w) & (w > 0)
    for b in range(k, n - k):
        left, right = np.arange(b - k, b), np.arange(b, b + k)
        geometry = right[None, :] - left[:, None] >= 2
        valid = geometry & finite[left, None] & finite[None, right]
        fractions[b] = valid.sum() / geometry.sum()
        diamond = a[left][:, right].toarray()
        counts[b] = diamond[valid].sum()
        if fractions[b] >= .9 and counts[b] >= 100:
            weights = w[left, None] * w[None, right]
            means[b] = (diamond[valid] * weights[valid]).mean()
    good = np.isfinite(means) & (means > 0)
    if not good.any():
        raise ValueError("no callable bins")
    score = np.full(n, np.nan)
    score[good] = np.log2(means[good] / np.median(means[good]))
    prominence, candidate = np.full(n, np.nan), np.zeros(n, bool)
    edges, pos = np.flatnonzero(np.diff(np.r_[False, good, False])), []
    for start, end in edges.reshape(-1, 2):
        peaks, props = find_peaks(-score[start:end], prominence=.1, wlen=81)
        peaks = peaks + start
        candidate[peaks] = True
        prominence[peaks] = props["prominences"]
        pos.extend(peaks[props["prominences"] >= 1.0].tolist())
    # Positives: minima of prominence >= 1. Negatives: score >= 0 and > 50 kb from every minimum of prominence >= 0.1.
    near = np.convolve(candidate.astype(int), np.ones(21, dtype=int), mode="same") > 0
    label = np.full(n, -1, dtype=int)
    label[good & ~near & (score >= 0)] = 0
    label[pos] = 1
    return pd.DataFrame({"start": np.asarray(z["start"], dtype=np.int64), "insulation_log2": score,
                         "prominence": prominence, "valid_pixel_fraction": fractions,
                         "raw_diamond_counts": counts, "label": label})


def candidates(cool: Path) -> pd.DataFrame:
    """Every labelled bin of the autosomes outside the edge buffer: start, label, chrom, group, unit_id."""
    frames = []
    for c in AUTOSOMES:
        frame = insulation(contacts(cool, c))
        n = len(frame)
        idx = np.arange(n)
        keep = (frame["label"].to_numpy() >= 0) & ~((idx < BUFFER_BINS) | (idx >= n - BUFFER_BINS))
        sub = frame.loc[keep, ["start", "label"]].copy()
        sub["chrom"] = c
        sub["group"] = c[3:]
        frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    out["unit_id"] = out["group"] + ":" + out["start"].astype(str)
    if out["unit_id"].duplicated().any():
        raise ValueError("a unit id appears twice")
    return out


# ------------------------------------------------------------------------------------------- peaks and motifs
def read_peaks(path: Path) -> dict:
    """narrowPeak -> {chrom: (sorted summit positions, signalValue)}; summit = chromStart + offset, 0-based."""
    rows = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith(("track", "#", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            if f[0] not in AUTOSOMES:
                continue
            start, end, signal, offset = int(f[1]), int(f[2]), float(f[6]), int(f[9])
            if offset < 0 or not (0 <= offset < end - start):
                continue
            rows.setdefault(f[0], ([], []))
            rows[f[0]][0].append(start + offset)
            rows[f[0]][1].append(signal)
    out = {}
    for chrom, (pos, sig) in rows.items():
        p, s = np.asarray(pos, dtype=np.int64), np.asarray(sig, dtype=np.float64)
        order = np.argsort(p, kind="stable")
        out[chrom] = (p[order], s[order])
    return out


def motif_positions() -> dict:
    """{chrom: sorted genomic starts of the CTCF peaks' best motif hits}.

    The scan is the one of 3DG-01 (`hic.motif_scan`: JASPAR MA0139.1 on the hg19 sequence of each usable CTCF peak
    interval, p <= 1e-4 per position and strand); only peaks whose best window reaches the threshold have a hit.
    """
    from .hic import motif_scan

    hits_path, _ = motif_scan(_source("ctcf"), _source("jaspar"))
    frame = pd.read_csv(hits_path, sep="\t", dtype={"chrom": str})
    hit = frame.loc[frame["has_hit"] == 1, ["chrom", "hit_genomic_start"]]
    return {f"chr{chrom}": np.sort(g["hit_genomic_start"].to_numpy(dtype=np.int64), kind="stable")
            for chrom, g in hit.groupby("chrom")}


# --------------------------------------------------------------------------------------------------- features
def _window_counts(points, values, centres, radius):
    """Count (and summed values) of the points in [c - r, c + r) for each centre."""
    lo = np.searchsorted(points, centres - radius, side="left")
    hi = np.searchsorted(points, centres + radius, side="left")
    n = (hi - lo).astype(np.float64)
    if values is None:
        return n, None
    prefix = np.concatenate([[0.0], np.cumsum(values)])
    return n, prefix[hi] - prefix[lo]


def features(frame: pd.DataFrame, peaks: dict, motifs: dict) -> np.ndarray:
    X = np.zeros((len(frame), len(FEATURES)), dtype=np.float64)
    col = {n: i for i, n in enumerate(FEATURES)}
    for chrom, g in frame.groupby("chrom", sort=False):
        rows = g.index.to_numpy()
        centres = g["start"].to_numpy(dtype=np.int64) + BIN // 2
        for mark in MARKS:
            pos, sig = peaks[mark].get(chrom, (np.empty(0, np.int64), np.empty(0, np.float64)))
            for w in WINDOWS:
                n, s = _window_counts(pos, sig, centres, w)
                X[rows, col[f"{mark}_peak_density_{w // 1000}kb"]] = n / (2 * w / 1000.0)
                X[rows, col[f"{mark}_signal_sum_{w // 1000}kb"]] = s
        pos = motifs.get(chrom, np.empty(0, np.int64))
        for w in WINDOWS:
            n, _ = _window_counts(pos, None, centres, w)
            X[rows, col[f"ctcf_motif_density_{w // 1000}kb"]] = n / (2 * w / 1000.0)
    if not np.isfinite(X).all():
        raise ValueError("a feature is not finite")
    return X.astype(np.float32)


def prepare_3dg02(out: Path) -> dict:
    frame = candidates(_source("cool"))
    peaks = {mark: read_peaks(_source(mark)) for mark in MARKS}
    X = features(frame, peaks, motif_positions())
    groups = frame["group"].to_numpy().astype("<U2")
    y = frame["label"].to_numpy().astype(np.int64)
    split = np.array([SPLIT_OF[g] for g in groups])
    parts = {s: {"X": X[split == s], "y": y[split == s], "items": frame["unit_id"].to_numpy()[split == s],
                 "groups": groups[split == s]} for s in ("train", "dev", "test")}
    meta = write_splits(out, parts, FEATURES, classes=CLASSES)
    meta["chromosomes"] = {s: sorted({g for g, t in SPLIT_OF.items() if t == s}, key=int) for s in ("train", "dev",
                                                                                                   "test")}
    meta["items_per_chromosome"] = dict(sorted(Counter(groups.tolist()).items(), key=lambda kv: int(kv[0])))
    return {"unit": "chromosome; an item is one 5 kb bin"} | meta


PREPARE = {"3DG-02": prepare_3dg02}
