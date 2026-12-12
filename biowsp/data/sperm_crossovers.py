"""GEN-02: the density of crossover events detected by single-sperm sequencing in 10 Mb windows of hg38.

Sources (downloaded once into $BIOWSP_RAW/sperm_crossovers/, the genome into $BIOWSP_RAW/genomes/):
  - the Sperm-seq crossover calls of Bell et al. 2020 (Nature 583:259; Zenodo record 3561081, CC BY 4.0):
    `allcrossovers_hg38.txt.gz` (813,122 events), `numbercrossoverspercell.txt.gz` and `autosomalploidy.txt.gz`
    (31,228 cells of 20 donors);
  - UCSC hg38: `hg38.chrom.sizes`, the assembly-gap table `gap.txt.gz` and the sequence `hg38.2bit` (835 MB);
  - the corrected Umap k100 single-read mappability BED (Bismap, https://bismap.hoffmanlab.org) and the JASPAR
    PRDM9 matrix MA1723.1.

Target. For donor d and window w, D[d,w] = the donor's non-artifact events whose whole localization interval
(1-based inclusive SNP bounds) lies inside w, divided by the donor's cells that are euploid (ploidy code `_`) for
the window's chromosome, divided by the window's physical length in Mb; the target is the mean of D over the 20
donors. Events whose interval crosses a window boundary enter no target. The source's artifact rule (per donor and
chromosome, every event of a 25-event sliding window with >= 23 events from one haplotype) is applied first.

Inputs (8, z-scored with the training chromosomes' mean and standard deviation): GC fraction, CpG
observed/expected, PRDM9 motif hits per non-N Mb (relative score >= 0.80, both strands), the best PRDM9 relative
score, the chromosome length, the distance to the nearest chromosome end, the fraction outside assembly gaps and
the fraction uniquely mappable (k100). Windows are kept when both fractions are >= 0.80 (270 of 300).

Split: whole chromosomes, by the first eight bytes of sha256(fixed key + chromosome) read as a fraction, cut at
0.60 / 0.80 into train / dev / test. Scanning the genome holds one chromosome's scores in memory (about 8 GB).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "sperm_crossovers"
SPLITS = ("train", "dev", "test")
WIDTH = 10_000_000
CHROMS = tuple(f"chr{i}" for i in range(1, 23))
# The fixed hash key of the published splits: its exact bytes decide every split.
SPLIT_KEY = bytes.fromhex("7031302d67656e30322d64657465637465642d64656e736974792d76327c").decode()
SPLIT_BOUNDS = (0.60, 0.80)

ZENODO = "https://zenodo.org/api/records/3561081/files/{}/content"
SOURCES = {  # name: (url, sha256, folder)
    "allcrossovers_hg38.txt.gz": (ZENODO.format("allcrossovers_hg38.txt.gz"),
                                  "0ea52421040e9fbe5995570ec23822add883b4a8bc5e59010daa5ecd708d0099", SOURCE),
    "numbercrossoverspercell.txt.gz": (ZENODO.format("numbercrossoverspercell.txt.gz"),
                                       "1dbe92b36f7ab40ecfbadb5d36e11db86709013ab3b3680949e6521567b962f9", SOURCE),
    "autosomalploidy.txt.gz": (ZENODO.format("autosomalploidy.txt.gz"),
                               "5b04ad167de5c6985a68254e461af65512d629f83c228545c29e218be0d67e36", SOURCE),
    "hg38.chrom.sizes": ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
                         "e1d9152418038457a959e949d99c9caf7ae3e4f87cfbb4ffe7d8b9a54ba1202b", SOURCE),
    "hg38.gap.txt.gz": ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/gap.txt.gz",
                        "c466135bf8553f007960b3bd7d747343d014143a0415c127d1452bbe484bf1c1", SOURCE),
    "k100.umap.bed.gz": ("https://bismap.hoffmanlab.org/raw/hg38/k100.umap.bed.gz",
                         "063c02b0d50334b43f358688b0573a2961480ddc697b13603674620a60b15fd0", SOURCE),
    "MA1723.1.jaspar": ("https://jaspar.elixir.no/api/v1/matrix/MA1723.1.jaspar",
                        "c2e5aae446f7aad4f57157a8bf97a0536a0e4680fb9bad15bd7ba20c1a12ee42", SOURCE),
    "hg38.2bit": ("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
                  "1f67aaa17a77b327738fe750ab37430a85dddf73c7d9189385ad1839259acec0", "genomes"),
}
OBSERVATIONS = ("allcrossovers_hg38.txt.gz", "numbercrossoverspercell.txt.gz", "autosomalploidy.txt.gz")

# PRDM9 motif rule: JASPAR MA1723.1, uniform background, 0.25 pseudocount per count, relative score
# (s - min) / (max - min), a hit at >= 0.80 on either strand, only N-free 24-mers wholly inside the window.
BASES = "TCAG"                       # 2bit code order; 4 is the code of an N
N_CODE = 4
COMPLEMENT = (2, 3, 0, 1)            # T<->A, C<->G in the code above
BACKGROUND = 0.25
PSEUDOCOUNT = 0.25
HIT_THRESHOLD = 0.80

FEATURE_MEANINGS = {
    "gc_fraction": "G+C bases divided by the non-N bases of the window, from hg38.2bit",
    "cpg_obs_exp": "observed CpG dinucleotides times non-N bases, divided by (C count x G count)",
    "prdm9_motif_hits_per_mb": "JASPAR MA1723.1 matches at relative score >= 0.80, both strands, per non-N Mb",
    "prdm9_max_relative_score": "the best PRDM9 relative profile score in the window, in [0, 1]",
    "chromosome_length_mb": "the physical length of the window's chromosome in hg38, in Mb",
    "distance_to_nearest_chromosome_end_mb": "min(window start, chromosome length - window end), in Mb",
    "non_gap_fraction": "the fraction of the window outside the UCSC hg38 assembly-gap intervals",
    "unique100_fraction": "the fraction of the window covered by the corrected Bismap k100 single-read mask",
}
FEATURE_ORDER = tuple(FEATURE_MEANINGS)


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def download() -> dict[str, Path]:
    return {name: fetch(url, raw(folder, name), sha256) for name, (url, sha256, folder) in SOURCES.items()}


def split_of(chromosome: str) -> str:
    """The whole-chromosome split: a fraction from the first eight bytes of the keyed sha256."""
    u = int.from_bytes(hashlib.sha256((SPLIT_KEY + chromosome).encode()).digest()[:8], "big") / 2.0 ** 64
    return "train" if u < SPLIT_BOUNDS[0] else ("dev" if u < SPLIT_BOUNDS[1] else "test")


def chromosome_sizes(path: Path) -> dict[str, int]:
    """The hg38 autosome lengths, in chr1..chr22 order."""
    result = {}
    for line in Path(path).read_text().splitlines():
        chromosome, size = line.split()
        if chromosome in CHROMS:
            if chromosome in result or int(size) <= 0:
                raise ValueError("duplicate/invalid chromosome length")
            result[chromosome] = int(size)
    if set(result) != set(CHROMS):
        raise ValueError("hg38 sizes must include all 22 autosomes")
    return {c: result[c] for c in CHROMS}


# ------------------------------------------------------------------------------------------------ the target
def _table(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def touched_windows(left: int, right: int, size: int, width: int) -> range:
    """1-based inclusive SNP bounds -> the 0-based half-open windows the interval touches."""
    if width <= 0 or not 1 <= left <= right <= size:
        raise ValueError("invalid localization bounds/window width")
    return range((left - 1) // width, (right - 1) // width + 1)


def artifact_mask(events: list[tuple[int, int, int]]) -> list[bool]:
    """The source's artifact rule for one donor and chromosome: in left-position order, every event of a 25-event
    sliding window with >= 23 events from one haplotype. Events are (left, right, from_haplotype)."""
    if any(e[2] not in (1, 2) for e in events):
        raise ValueError("unknown haplotype")
    order = sorted(range(len(events)), key=lambda i: events[i][0])
    prefix = [0]
    for i in order:
        prefix.append(prefix[-1] + (events[i][2] == 1))
    delta = [0] * (len(events) + 1)
    for start in range(max(0, len(events) - 24)):
        n = prefix[start + 25] - prefix[start]
        if n >= 23 or n <= 2:
            delta[start] += 1
            delta[start + 25] -= 1
    mask, active = [False] * len(events), 0
    for j, i in enumerate(order):
        active += delta[j]
        mask[i] = active > 0
    return mask


def load_observations(paths: dict[str, Path], sizes: dict[str, int]):
    """Donors, euploid cells per donor and chromosome, the events per donor and chromosome, and a census. The
    three tables must join exactly and every event must sit on a euploid cell/chromosome."""
    events_path, counts_path, ploidy_path = (paths[name] for name in OBSERVATIONS)
    counts = {(r["donor"], r["cell"]): r for r in _table(counts_path)}
    ploidy_rows = list(_table(ploidy_path))
    ploidy = {(r["donor"], r["cell"]): r for r in ploidy_rows}
    if len(counts) != sum(1 for _ in _table(counts_path)) or len(ploidy) != len(ploidy_rows):
        raise ValueError("duplicate donor/cell identity")
    if counts.keys() != ploidy.keys():
        raise ValueError("count and ploidy cell IDs do not join exactly")
    donors = sorted({d for d, _ in counts})
    exposure = Counter((d, c) for (d, _), r in ploidy.items() for c in sizes if r[c] == "_")
    found, events = Counter(), defaultdict(list)
    n_events = 0
    for r in _table(events_path):
        key, c = (r["donor"], r["cell"]), r["chr"]
        if key not in counts or c not in sizes:
            raise ValueError("event lacks a cell/chromosome opportunity record")
        left, right = int(r["pos.leftbound"]), int(r["pos.rightbound"])
        touched_windows(left, right, sizes[c], WIDTH)
        hap, other = int(r["from.haplotype"]), int(r["to.haplotype"])
        if {hap, other} != {1, 2}:
            raise ValueError("invalid haplotype transition")
        if ploidy[key][c] != "_":
            raise ValueError("event on an ineligible donor/cell/chromosome")
        events[key[0], c].append((left, right, hap))
        found[key, c] += 1
        n_events += 1
    for key, row in counts.items():
        if sum(int(row[c]) for c in sizes) != int(row["all"]):
            raise ValueError("per-cell chromosome counts do not sum to all")
        for c in sizes:
            if found[key, c] != int(row[c]):
                raise ValueError("event/count reconciliation failed")
    if not counts or not n_events or any(exposure[d, c] <= 0 for d in donors for c in sizes):
        raise ValueError("empty observations or donor/chromosome with zero eligible exposure")
    return donors, exposure, events, {"events": n_events, "cells": len(counts), "donors": len(donors),
                                      "cells_by_donor": dict(Counter(d for d, _ in counts))}


def density_rows(donors, exposure, events, sizes, width):
    """Donor-window rows (counts and density) and window rows (the equal-donor target), every window of every
    autosome, zeros kept, and the event census."""
    raw_count, kept_count, uncertain, artefacts = Counter(), Counter(), Counter(), Counter()
    tally = Counter()
    for (donor, chromosome), group in events.items():
        flags = artifact_mask(group)
        for event, flagged in zip(group, flags):
            hit = touched_windows(event[0], event[1], sizes[chromosome], width)
            tally["artifact_events"] += int(flagged)
            if len(hit) == 1:
                key = donor, chromosome, hit.start
                raw_count[key] += 1
                tally["raw_contained_events"] += 1
                if flagged:
                    artefacts[key] += 1
                else:
                    kept_count[key] += 1
                    tally["retained_contained_events"] += 1
            else:
                tally["raw_boundary_crossing_events"] += 1
                if flagged:
                    tally["artifact_boundary_crossing_events"] += 1
                else:
                    tally["retained_boundary_crossing_events"] += 1
                    for j in hit:
                        uncertain[donor, chromosome, j] += 1
    rows, aggregate = [], []
    for c, length in sizes.items():
        for j, start in enumerate(range(0, length, width)):
            end = min(start + width, length)
            local = []
            for d in donors:
                key, n = (d, c, j), exposure[d, c]
                rate = kept_count[key] / n / ((end - start) / 1_000_000)
                row = {"build": "hg38", "chr": c, "start": start, "end": end, "donor": d,
                       "eligible_cell_count": n, "callable_bp": "", "raw_contained_count": raw_count[key],
                       "artifact_contained_count": artefacts[key], "retained_contained_count": kept_count[key],
                       "uncertain_overlap_count": uncertain[key], "detected_localized_events_per_sperm_per_mb": rate,
                       "block": c}
                rows.append(row)
                local.append(row)
            aggregate.append({"build": "hg38", "chr": c, "start": start, "end": end, "block": c,
                              "n_donors": len(donors),
                              "equal_donor_density": sum(r["detected_localized_events_per_sperm_per_mb"]
                                                         for r in local) / len(local),
                              "pooled_density_sensitivity": sum(r["retained_contained_count"] for r in local)
                              / sum(r["eligible_cell_count"] for r in local) / ((end - start) / 1_000_000)})
    return rows, aggregate, dict(tally) | {"window_bp": width, "windows": len(aggregate)}


def reference_qc(sizes: dict[str, int], gap_table: Path, umap_bed: Path, width: int) -> list[dict]:
    """Per window, the fraction outside the UCSC assembly gaps and the fraction covered by the k100 Umap BED
    (0-based half-open; intervals merged before counting, an omitted position counts as not unique), and whether
    both are >= 0.80."""
    layers = []
    for path, indexes in ((gap_table, (1, 2, 3)), (umap_bed, (0, 1, 2))):
        by_chrom = defaultdict(list)
        with gzip.open(path, "rt") as stream:
            for line in stream:
                if line.startswith(("track", "browser", "#")) or not line.strip():
                    continue
                row = line.split()
                c, start, end = row[indexes[0]], int(row[indexes[1]]), int(row[indexes[2]])
                if c not in sizes:
                    continue
                if not 0 <= start < end <= sizes[c]:
                    raise ValueError("reference interval out of chromosome bounds")
                by_chrom[c].append((start, end))
        merged = {}
        for c, intervals in by_chrom.items():
            union = []
            for start, end in sorted(intervals):
                if union and start <= union[-1][1]:
                    union[-1] = (union[-1][0], max(end, union[-1][1]))
                else:
                    union.append((start, end))
            merged[c] = union
        layers.append(merged)

    def coverage(layer, c, start, end):
        return sum(max(0, min(end, b) - max(start, a)) for a, b in layer.get(c, []) if b > start and a < end)

    windows = []
    for c, length in sizes.items():
        for start in range(0, length, width):
            end = min(start + width, length)
            ng = 1 - coverage(layers[0], c, start, end) / (end - start)
            um = coverage(layers[1], c, start, end) / (end - start)
            windows.append({"chr": c, "start": start, "end": end, "non_gap_fraction": ng,
                            "unique100_fraction": um, "reference_eligible": ng >= .8 and um >= .8})
    return windows


# ------------------------------------------------------------------------------------------------ the inputs
def two_bit_index(handle) -> tuple[str, dict[str, int]]:
    """(byte order, {sequence name: file offset}) of a UCSC .2bit file."""
    head = handle.read(4)
    for order in ("<", ">"):
        if struct.unpack(order + "I", head)[0] == 0x1A412743:
            break
    else:
        raise ValueError("not a 2bit file: bad signature")
    version, count, _reserved = struct.unpack(order + "III", handle.read(12))
    if version != 0:
        raise ValueError(f"2bit version {version} is not the 32-bit-offset format this reader implements")
    index = {}
    for _ in range(count):
        name = handle.read(handle.read(1)[0]).decode("ascii")
        index[name] = struct.unpack(order + "I", handle.read(4))[0]
    return order, index


def two_bit_sequence(handle, order: str, offset: int) -> np.ndarray:
    """One sequence as uint8 codes (T=0, C=1, A=2, G=3, N=4), read upper-case (soft-mask blocks ignored)."""
    handle.seek(offset)
    dna_size, n_blocks = struct.unpack(order + "II", handle.read(8))
    dtype = np.dtype(order + "u4")
    n_starts = np.frombuffer(handle.read(4 * n_blocks), dtype=dtype)
    n_sizes = np.frombuffer(handle.read(4 * n_blocks), dtype=dtype)
    mask_blocks = struct.unpack(order + "I", handle.read(4))[0]
    handle.seek(8 * mask_blocks, 1)
    struct.unpack(order + "I", handle.read(4))                    # reserved
    bits = np.unpackbits(np.frombuffer(handle.read((dna_size + 3) // 4), dtype=np.uint8))
    codes = (bits[0::2] * 2 + bits[1::2]).astype(np.uint8)[:dna_size]
    if len(codes) != dna_size:
        raise ValueError("truncated 2bit record")
    for start, size in zip(n_starts.tolist(), n_sizes.tolist()):
        codes[start:start + size] = N_CODE
    return codes


def read_jaspar(path: Path) -> tuple[str, str, np.ndarray]:
    """(matrix id, name, counts (4, W)) of a JASPAR count matrix, rows A, C, G, T."""
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines[0].startswith(">"):
        raise ValueError("not a JASPAR matrix file")
    matrix_id, _, name = lines[0][1:].partition("\t")
    rows = {}
    for line in lines[1:]:
        letter = line.split()[0]
        rows[letter] = [float(v) for v in line[line.index("[") + 1:line.rindex("]")].split()]
    if sorted(rows) != ["A", "C", "G", "T"] or len({len(v) for v in rows.values()}) != 1:
        raise ValueError("a JASPAR count matrix has four equally long rows A, C, G, T")
    return matrix_id.strip(), name.strip(), np.array([rows[b] for b in "ACGT"], dtype=np.float64)


def log_odds(counts: np.ndarray) -> np.ndarray:
    """(4, W) counts -> log2 odds against the uniform background, with the pseudocount."""
    p = (counts + PSEUDOCOUNT) / (counts.sum(axis=0, keepdims=True) + 4 * PSEUDOCOUNT)
    return np.log2(p / BACKGROUND)


def lookup_tables(pwm_acgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-position score lookups over the 2bit codes for the forward and the reverse-complement strand (N scores
    0 and is masked separately), and the best and worst possible scores."""
    width = pwm_acgt.shape[1]
    by_code = np.zeros((5, width))
    for code, base in enumerate(BASES):
        by_code[code] = pwm_acgt["ACGT".index(base)]
    forward = np.zeros((width, 5))
    reverse = np.zeros((width, 5))
    for j in range(width):
        for code in range(4):
            forward[j, code] = by_code[code, j]
            reverse[j, code] = by_code[COMPLEMENT[code], width - 1 - j]
    best = float(pwm_acgt.max(axis=0).sum())
    worst = float(pwm_acgt.min(axis=0).sum())
    return forward, reverse, best, worst


def relative_scores(codes: np.ndarray, forward: np.ndarray, reverse: np.ndarray, best: float, worst: float):
    """(best-strand relative score of every motif-width start, the window there holds no N) over one sequence."""
    width = forward.shape[0]
    n = len(codes) - width + 1
    if n <= 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    scale = 1.0 / (best - worst)
    scores = np.zeros(n)
    other = np.zeros(n)
    clean = np.ones(n, dtype=bool)
    for j in range(width):
        window = codes[j:j + n]
        scores += np.take(forward[j], window)
        other += np.take(reverse[j], window)
        clean &= window != N_CODE
    scores -= worst
    scores *= scale
    other -= worst
    other *= scale
    np.maximum(scores, other, out=scores)
    return scores, clean


def sequence_counts(codes: np.ndarray, start: int, end: int) -> dict:
    """GC fraction and CpG observed/expected of one window over its non-N bases (None when undefined)."""
    block = codes[start:end]
    valid = int((block != N_CODE).sum())
    c = int((block == 1).sum())
    g = int((block == 3).sum())
    cpg = int(np.count_nonzero((block[:-1] == 1) & (block[1:] == 3))) if len(block) > 1 else 0
    gc = (c + g) / valid if valid else None
    obs_exp = (cpg * valid) / (c * g) if c and g and valid else None
    return {"n_valid_bases": valid, "gc_fraction": gc, "cpg_obs_exp": obs_exp}


def motif_counts(scores: np.ndarray, clean: np.ndarray, start: int, end: int, width: int) -> dict:
    """Hits and the best relative score among the N-free motif-width windows lying wholly inside [start, end)."""
    last = end - width + 1
    if last <= start or start >= len(scores):
        return {"prdm9_motif_hits": 0, "prdm9_max_relative_score": None}
    sub_clean = clean[start:min(last, len(scores))]
    sub = scores[start:min(last, len(scores))]
    if not int(sub_clean.sum()):
        return {"prdm9_motif_hits": 0, "prdm9_max_relative_score": None}
    kept = sub[sub_clean]
    return {"prdm9_motif_hits": int((kept >= HIT_THRESHOLD).sum()), "prdm9_max_relative_score": float(kept.max())}


def reference_features(paths: dict[str, Path], sizes: dict[str, int], qc: list[dict], width: int) -> list[dict]:
    """The eight inputs of every window (None where a sequence quantity is undefined)."""
    matrix_id, matrix_name, counts = read_jaspar(paths["MA1723.1.jaspar"])
    forward, reverse, best, worst = lookup_tables(log_odds(counts))
    motif_width = counts.shape[1]
    mask = {(r["chr"], r["start"], r["end"]): r for r in qc}
    out = []
    with open(paths["hg38.2bit"], "rb") as handle:
        order, index = two_bit_index(handle)
        missing = [c for c in CHROMS if c not in index]
        if missing:
            raise ValueError(f"2bit file lacks {missing}")
        for chromosome in CHROMS:
            codes = two_bit_sequence(handle, order, index[chromosome])
            if len(codes) != sizes[chromosome]:
                raise ValueError(f"{chromosome}: 2bit length {len(codes)} != {sizes[chromosome]}")
            scores, clean = relative_scores(codes, forward, reverse, best, worst)
            for start in range(0, len(codes), width):
                end = min(start + width, len(codes))
                seq = sequence_counts(codes, start, end)
                mot = motif_counts(scores, clean, start, end, motif_width)
                per_mb = seq["n_valid_bases"] / 1_000_000
                qc_row = mask[(chromosome, start, end)]
                out.append({"chr": chromosome, "start": start, "end": end,
                            "gc_fraction": seq["gc_fraction"], "cpg_obs_exp": seq["cpg_obs_exp"],
                            "prdm9_motif_hits_per_mb": mot["prdm9_motif_hits"] / per_mb if per_mb else None,
                            "prdm9_max_relative_score": mot["prdm9_max_relative_score"],
                            "chromosome_length_mb": sizes[chromosome] / 1_000_000,
                            "distance_to_nearest_chromosome_end_mb": min(start, sizes[chromosome] - end) / 1_000_000,
                            "non_gap_fraction": qc_row["non_gap_fraction"],
                            "unique100_fraction": qc_row["unique100_fraction"],
                            "reference_eligible": qc_row["reference_eligible"]})
            del codes, scores, clean
    return out


# ------------------------------------------------------------------------------------------------ preparation
def panel(paths: dict[str, Path]) -> tuple[list[dict], dict]:
    """Every 10 Mb window with its split, eligibility, target and inputs, and the event census."""
    sizes = chromosome_sizes(paths["hg38.chrom.sizes"])
    donors, exposure, events, census = load_observations(paths, sizes)
    _, windows, tally = density_rows(donors, exposure, events, sizes, WIDTH)
    qc = reference_qc(sizes, paths["hg38.gap.txt.gz"], paths["k100.umap.bed.gz"], WIDTH)
    inputs = reference_features(paths, sizes, qc, WIDTH)
    rows = []
    for label, x in zip(windows, inputs):
        if (label["chr"], label["start"], label["end"]) != (x["chr"], x["start"], x["end"]):
            raise ValueError("the target and input tables are not in the same window order")
        values = {f: x[f] for f in FEATURE_ORDER}
        if x["reference_eligible"] and any(v is None for v in values.values()):
            raise ValueError(f"{x['chr']}:{x['start']}: an eligible window has an undefined input")
        rows.append({"chr": x["chr"], "start": x["start"], "end": x["end"], "split": split_of(x["chr"]),
                     "reference_eligible": x["reference_eligible"], "target": label["equal_donor_density"],
                     "x": values})
    return rows, census | tally


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[r["x"][f] for f in FEATURE_ORDER] for r in rows], dtype=np.float64)


def prepare_meiotic_recombination_rate(out: Path) -> dict:
    rows, census = panel(download())
    eligible = [r for r in rows if r["reference_eligible"]]
    by_split = {s: [r for r in eligible if r["split"] == s] for s in SPLITS}
    if min(len(v) for v in by_split.values()) == 0:
        raise ValueError("a split has no eligible window")
    chrom_of_split = {s: sorted({r["chr"] for r in by_split[s]}, key=CHROMS.index) for s in SPLITS}

    raw_train = _matrix(by_split["train"])
    mean = raw_train.mean(axis=0)
    sd = raw_train.std(axis=0, ddof=0)
    if not np.isfinite(mean).all() or (sd <= 0).any():
        raise ValueError("an input is constant or not finite among the training windows")
    (out / "features.txt").write_text("\n".join(FEATURE_ORDER) + "\n")
    split_meta = {}
    for s in SPLITS:
        part = by_split[s]
        X = (_matrix(part) - mean) / sd
        y = np.array([r["target"] for r in part], dtype=np.float64)
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError(f"{s}: a non-finite value reached the arrays")
        np.savez_compressed(
            out / f"{s}.npz", X=X, y=y,
            group=np.array([r["chr"] for r in part], dtype="<U5"),
            window_start=np.array([r["start"] for r in part], dtype=np.int64),
            window_end=np.array([r["end"] for r in part], dtype=np.int64))
        split_meta[s] = {"n": len(part), "n_chromosomes": len(chrom_of_split[s]),
                         "chromosomes": chrom_of_split[s],
                         "windows_of_chromosome": {c: sum(r["chr"] == c for r in part) for c in chrom_of_split[s]}}
        if s != "test":
            split_meta[s].update(target_min=float(y.min()), target_median=float(np.median(y)),
                                 target_max=float(y.max()), target_mean=float(y.mean()),
                                 zero_targets=int((y == 0).sum()))

    stats_by_feature = {}
    for i, f in enumerate(FEATURE_ORDER):
        column = raw_train[:, i]
        stats_by_feature[f] = {
            "train_min_median_max": [float(column.min()), float(np.median(column)), float(column.max())],
            "train_mean": float(mean[i]), "train_sd": float(sd[i]), "unit": FEATURE_MEANINGS[f]}
    return {
        "task": "meiotic_recombination_rate", "pid": "GEN-02", "domain": "GEN",
        "endpoint": ("equal-donor density of unambiguously localized, non-artifact crossover events detected by "
                     "Sperm-seq per fixed 10 Mb hg38 reference window per QC-euploid sperm (events / sperm / "
                     "reference Mb)"),
        "endpoint_is_not": ["a callable recombination rate", "a corrected recombination rate",
                            "an estimate of the local meiotic recombination rate"],
        "label_rule": ("D[d,w] = non-artifact events whose whole localization interval lies in w, divided by the "
                       "donor's QC-euploid cells of chr(w), divided by the window's physical reference length in "
                       "Mb; the target is the equal-weight mean of D over the 20 donors"),
        "boundary_rule": ("a localization interval that crosses a window boundary enters no target and is never "
                          "assigned a midpoint or split"),
        "artifact_rule": ("the source's own: per donor and chromosome, the union of 25-event sliding windows with "
                          ">= 23 events from one haplotype"),
        "eligibility_rule": "non_gap_fraction >= 0.80 AND unique100_fraction >= 0.80 over the full window",
        "n_windows_total": len(rows), "n_windows_eligible": len(eligible),
        "n_features": len(FEATURE_ORDER), "features": list(FEATURE_ORDER),
        "feature_meanings": FEATURE_MEANINGS, "feature_train_stats": stats_by_feature,
        "feature_scaling": "z-scored with the mean and standard deviation of the training chromosomes only",
        "never_inputs": ["measured crossover counts", "per-window uncertainty counts", "artifact counts",
                         "eligible cell counts", "crossoverzones_hg38.txt", "any derived recombination map",
                         "the window's own target"],
        "unit": "chromosome",
        "split_rule": ("whole chromosomes: the first eight bytes of sha256(fixed key + chromosome) read as a "
                       "fraction in [0, 1), train below 0.60, dev below 0.80, test above"),
        "split_of_chromosome": {c: split_of(c) for c in CHROMS}, "split": split_meta,
        "census": census,
        "motif_rule": {"matrix": "MA1723.1", "name": "PRDM9", "background": BACKGROUND, "pseudocount": PSEUDOCOUNT,
                       "relative_score": "(score - min) / (max - min)", "hit_threshold": HIT_THRESHOLD,
                       "strands": "both; a position over the threshold on both strands is one hit",
                       "placement": "only N-free motif windows wholly inside the window",
                       "soft_mask": "ignored; sequence read upper-case"},
        "sources": {name: {"url": url, "sha256": sha256} for name, (url, sha256, _) in SOURCES.items()},
    }


PREPARE = {"GEN-02": prepare_meiotic_recombination_rate}
