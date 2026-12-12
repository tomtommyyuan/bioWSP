"""CTCF occupancy of its motif sites in PC-3 prostate cancer cells (NUC-14), from the ENCODE portal and HOCOMOCO v12.

Items. Every match of the HOCOMOCO v12 CORE motif `CTCF.H12CORE.0.P.B` (20 positions) on either strand of chr1-chr22
and chrX of GRCh38 (ENCODE's no-alt analysis set) that scores at least the collection's standard threshold for
P < 1e-4; overlapping matches (chained, on either strand) form one locus whose best-scoring match is the site. Sites
whose 101-bp window overlaps the ENCODE exclusion list (ENCFF356LFX) or holds a letter other than A, C, G, T, or
whose 1,001-bp accessibility window runs past a chromosome end, are left out, and the 100,000 remaining sites with
the smallest hash u = sha256("0:<chrom>:<centre>:<strand>") / 2^64 are kept. The scan and the sample never read a
ChIP-seq file.

Label. 1 (occupied) if the 20-bp match overlaps by at least 1 bp a peak of the conservative IDR thresholded peaks
(ENCFF450JNO) of the CTCF ChIP-seq experiment of PC-3 (ENCSR359LOD); ambiguous, and left out, if it does not but
overlaps a peak of one of the experiment's seven other GRCh38 peak files (pseudo-replicate IDR thresholded and
unthresholded IDR-ranked peaks); 0 otherwise. The factor and the cell line are the pair, among the final evaluation
factor/cell-type pairs of the ENCODE-DREAM challenge, with exactly one released ChIP-seq experiment and exactly one
DNase-seq experiment of the cell type on the portal; the labels are computed here from the portal's files.

Inputs. The one-hot 101-bp window read 5' to 3' on the strand of the match (offset 0 = the motif's 11th position),
then five measurements of the DNase-seq experiment of PC-3 (ENCSR052AWE; signal ENCFF599UKS and peaks ENCFF698OMW,
biological replicate 1). Split: whole 5-Mb GRCh38 blocks by a hash of the block's name; sites within 50 kb of a cut
between two blocks are left out.

Needs pyfaidx (FASTA access) and pyBigWig (the signal track). The genome scan takes about ten minutes.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "ctcf_occupancy"
FACTOR, CELL = "CTCF", "PC-3"
CHIP, DNASE = "ENCSR359LOD", "ENCSR052AWE"
TRUTH = "ENCFF450JNO"                 # conservative IDR thresholded peaks, GRCh38
AMBIGUITY = ("ENCFF164ZXP", "ENCFF961NJT", "ENCFF456MYE",          # IDR thresholded peaks (pseudo-replicates)
             "ENCFF224ONU", "ENCFF881MZA", "ENCFF639OQJ", "ENCFF066OZD")   # IDR ranked peaks (relaxed)
DNASE_PEAKS, DNASE_SIGNAL, EXCLUSION = "ENCFF698OMW", "ENCFF599UKS", "ENCFF356LFX"
ENCODE_FILES = {  # accession: (extension, sha256)
    "ENCFF450JNO": ("bed.gz", "5f7974be217ad79d943430b8900d4095fd57b72d4c75ade0c9991cc019030e91"),
    "ENCFF164ZXP": ("bed.gz", "28697786a87d6772ededd929fb7cf3ef5ccc301e95cd36a44ce4be74140367c6"),
    "ENCFF961NJT": ("bed.gz", "19e69677715644c4407f3ea1a61df300227ee569f93204ebdfb52125e5a9ff69"),
    "ENCFF456MYE": ("bed.gz", "66f98b3749f140b4809d3f49df49c294609a2f021c9449b15bfe75ae78f18b2a"),
    "ENCFF224ONU": ("bed.gz", "485657c0a3040d535af9d6241de349028cc576e8aa02a91f15fea2d4e03e0091"),
    "ENCFF881MZA": ("bed.gz", "c78c61472c25d2a4a341d7257b4c0664df4c1fa5edfcb62e3e606e8d7cfc6b88"),
    "ENCFF639OQJ": ("bed.gz", "bc5f6c392b02458c1dbf59d0595af7cd0352224175436af922a6cd976c5b7302"),
    "ENCFF066OZD": ("bed.gz", "2f387597abb868edc7b40a0b94e937625e37c59ce5969f85d1664ead0d62e23f"),
    "ENCFF698OMW": ("bed.gz", "071c767c5906fc994a2d3b727bde8c3f89c26f5938a107eb86e2b22666dd6b1a"),
    "ENCFF599UKS": ("bigWig", "3a0b0606c7e0790c34c851054de669f8ee271d1c5afc0f34d4e64c7bcfa442ff"),
    "ENCFF356LFX": ("bed.gz", "a9d086ce90ca67f933b29adfbff56ea768bbce2ec4b0d51e2d405e5a1d61bb56"),
}
ENCODE_URL = "https://www.encodeproject.org/files/{acc}/@@download/{acc}.{ext}"
HOCOMOCO_URL = "https://hocomoco12.autosome.org/final_bundle/hocomoco12/H12CORE"
HOCOMOCO_FILES = {  # file: (path under the bundle, sha256)
    "H12CORE_pwms.txt": ("formatted_motifs/H12CORE_pwms.txt",
                         "9312766ed4091f087e80ed75eb3dcaa84f6fbc51a17b4398f87fa2aef6b0deac"),
    "H12CORE_annotation.jsonl": ("H12CORE_annotation.jsonl",
                                 "7d9713efa5b28786e5be8642ec72b1fe74449812dda1257f828ca7c1fe138c58"),
}
GENOME = "GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta.gz"
GENOME_URL = f"https://www.encodeproject.org/files/GRCh38_no_alt_analysis_set_GCA_000001405.15/@@download/{GENOME}"
GENOME_SHA256 = "fb4243ebb014caf27111f24dd62b7ce42160f28581da6f8fcd6cba5977778d02"

MOTIF, PVALUE = "CTCF.H12CORE.0.P.B", "0.0001"     # PVALUE: a key of the motif's `standard_thresholds`
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
CHUNK = 16_000_000                    # placements scored at a time (memory only; the result does not depend on it)
SEED = 0                              # the seed of both hash rules: the sample key and `_hash01`
N_SAMPLE = 100_000
HALF, ACCESS_HALF = 50, 500           # the sequence window is 2 * HALF + 1 = 101 bp, the accessibility window 1,001 bp
LENGTH = 2 * HALF + 1
WIDTH, CENTRE_INDEX = 20, 10          # the motif's length and the position of it that is offset 0
DISTANCE_CAP = 1_000_000
DNA = "ACGT"
OFFSETS = list(range(-HALF, HALF + 1))
SEQ_FEATURES = [f"pos_{k}_{b}" for k in OFFSETS for b in DNA]
DNASE_FEATURES = ["dnase_motif", "dnase_100bp", "dnase_1kb", "dnase_peak", "dnase_peak_distance"]
FEATURES = SEQ_FEATURES + DNASE_FEATURES
CLASSES = ["not_occupied", "occupied"]
SITE_COLUMNS = ["chrom", "start", "end", "strand", "score", "centre", "matches_in_cluster"]
SAMPLE_COLUMNS = ["chrom", "start", "end", "strand", "centre", "score", "u", "window"] + DNASE_FEATURES
COMPLEMENT = str.maketrans("ACGT", "TGCA")
DNASE_TEXT = {
    "dnase_motif": ("log2(1 + mean signal over the 20 bp of the motif match)", "log2 of the signal"),
    "dnase_100bp": ("log2(1 + mean signal over the 101 bp of the sequence window)", "log2 of the signal"),
    "dnase_1kb": ("log2(1 + mean signal over the 1,001 bp centred on the site)", "log2 of the signal"),
    "dnase_peak": ("1 if the motif match overlaps a DNase-seq peak by at least 1 bp, else 0", "0 or 1"),
    "dnase_peak_distance": ("log10(1 + distance in bp from the site's centre to the nearest DNase-seq peak); 0 inside "
                            "a peak, at most log10(1 + 10^6)", "log10 of bp")}

# Blocks and splits: a block is 5 Mb of a GRCh38 chromosome counted from its start (the last block takes a remainder
# shorter than half a block); a site within GUARD of a cut between two blocks is left out; a block's hash decides
# its split.
BLOCK, GUARD = 5_000_000, 50_000
TRAIN, DEV = 0.55, 0.70               # the hash of a block: below 0.55 train, below 0.70 dev, else test
GRCH38 = {"chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555, "chr5": 181538259,
          "chr6": 170805979, "chr7": 159345973, "chr8": 145138636, "chr9": 138394717, "chr10": 133797422,
          "chr11": 135086622, "chr12": 133275309, "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
          "chr16": 90338345, "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
          "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415}
SPLIT_RULE = (f"whole genomic blocks are held out. A block is {BLOCK // 1_000_000} Mb of a GRCh38 chromosome, counted "
              f"from its start (the last block of a chromosome takes a remainder shorter than half a block); a site "
              f"whose centre lies within {GUARD // 1000} kb of a cut between two blocks is left out, so sites of "
              f"different blocks are more than {2 * GUARD // 1000} kb apart. u = first 8 bytes of sha256('{SEED}:' + "
              f"block name) / 2^64; train u < {TRAIN}, dev u < {DEV}, test otherwise")


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def _hash01(key: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:16], 16) / 2 ** 64


def n_blocks(chrom: str) -> int:
    """A chromosome's length in blocks, rounded: the last block takes a remainder shorter than half a block."""
    return max(1, int(GRCH38[chrom] / BLOCK + 0.5))


def block_index(chrom: str, pos) -> np.ndarray:
    """The index of the block of 0-based positions on one chromosome."""
    return np.minimum(np.asarray(pos, dtype=np.int64) // BLOCK, n_blocks(chrom) - 1)


def block_of(chrom: str, pos: int) -> str:
    """The block a GRCh38 position lies in: the chromosome and the block's first megabase."""
    return f"{chrom}:{int(block_index(chrom, pos)) * BLOCK // 1_000_000}Mb"


def in_guard(chrom: str, pos) -> np.ndarray:
    """Whether 0-based positions lie within GUARD of a cut between two blocks of the chromosome."""
    pos = np.asarray(pos, dtype=np.int64)
    k = (pos + BLOCK // 2) // BLOCK                        # the nearest multiple of BLOCK
    cut = k * BLOCK
    is_cut = (k >= 1) & (k <= n_blocks(chrom) - 1)         # a chromosome's ends are not cuts; nor is an absorbed one
    return is_cut & (pos >= cut - GUARD) & (pos < cut + GUARD)


def split_of(block: str) -> str:
    u = _hash01(block)
    return "train" if u < TRAIN else "dev" if u < DEV else "test"


# ------------------------------------------------------------------------------------------------ source files
def download() -> dict:
    """Fetch every source file once (checked against its sha256); returns their local paths."""
    paths = {}
    for acc, (ext, sha) in ENCODE_FILES.items():
        paths[acc] = fetch(ENCODE_URL.format(acc=acc, ext=ext), _raw(f"{acc}.{ext}"), sha)
    for name, (rel, sha) in HOCOMOCO_FILES.items():
        paths[name] = fetch(f"{HOCOMOCO_URL}/{rel}", raw("hocomoco12", name), sha)
    paths["genome"] = genome_fasta()
    return paths


def genome_fasta() -> Path:
    """ENCODE's GRCh38 no-alt analysis set, downloaded once and kept uncompressed beside the archive for random
    access (pyfaidx indexes it on first use)."""
    gz = fetch(GENOME_URL, raw("genomes", GENOME), GENOME_SHA256)
    fa = gz.with_suffix("")
    if not fa.exists():
        tmp = fa.with_name(fa.name + ".part")
        with gzip.open(gz, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
        tmp.rename(fa)
    return fa


def _fasta(genome: Path):
    try:
        import pyfaidx
    except ImportError as e:
        raise RuntimeError("NUC-14 needs pyfaidx (pip install pyfaidx; built with 0.9.2.2)") from e
    return pyfaidx.Fasta(str(genome), as_raw=True, sequence_always_upper=False)


def read_bed(path) -> dict:
    """{chrom: (starts, ends)} of a gzipped BED file, merged where intervals overlap or touch, sorted."""
    raw_iv: dict = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            c, a, b = line.split("\t")[:3]
            raw_iv.setdefault(c, []).append((int(a), int(b)))
    return _merge(raw_iv)


def merge_beds(beds: list[dict]) -> dict:
    """The union of several merged interval sets, merged again."""
    raw_iv: dict = {}
    for m in beds:
        for c, (s, e) in m.items():
            raw_iv.setdefault(c, []).extend(zip(s.tolist(), e.tolist()))
    return _merge(raw_iv)


def _merge(raw_iv: dict) -> dict:
    out = {}
    for c, iv in raw_iv.items():
        iv.sort()
        s, e = [iv[0][0]], [iv[0][1]]
        for a, b in iv[1:]:
            if a <= e[-1]:
                e[-1] = max(e[-1], b)
            else:
                s.append(a)
                e.append(b)
        out[c] = (np.array(s, np.int64), np.array(e, np.int64))
    return out


def overlaps(merged: dict, chrom: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether each half-open interval [a, b) of one chromosome overlaps a merged interval by at least 1 bp."""
    if chrom not in merged:
        return np.zeros(len(a), dtype=bool)
    s, e = merged[chrom]
    i = np.searchsorted(s, b, side="left") - 1             # the last interval that starts before b
    return (i >= 0) & (e[np.maximum(i, 0)] > a)


def distance(merged: dict, chrom: str, x: np.ndarray) -> np.ndarray:
    """bp from each position x to the nearest merged interval [s, e) (0 inside one), capped at DISTANCE_CAP."""
    if chrom not in merged:
        return np.full(len(x), DISTANCE_CAP, dtype=np.int64)
    s, e = merged[chrom]
    i = np.searchsorted(s, x, side="right") - 1            # the last interval starting at or before x
    left = np.where(i >= 0, np.where(e[np.maximum(i, 0)] > x, 0, x - (e[np.maximum(i, 0)] - 1)), DISTANCE_CAP)
    j = i + 1
    right = np.where(j < len(s), s[np.minimum(j, len(s) - 1)] - x, DISTANCE_CAP)
    return np.minimum(np.minimum(left, right), DISTANCE_CAP).astype(np.int64)


# ------------------------------------------------------------------------------------------------ the motif scan
def read_pwm(path: Path, name: str) -> np.ndarray:
    """The log-odds matrix of one motif of H12CORE_pwms.txt: (w, 4), columns A, C, G, T."""
    rows, on = [], False
    for line in open(path):
        if line.startswith(">"):
            if on:
                break
            on = line[1:].strip() == name
            continue
        if on and line.strip():
            rows.append([float(x) for x in line.split()])
    m = np.array(rows, dtype=np.float64)
    assert m.ndim == 2 and m.shape[1] == 4 and len(m) >= 5, f"{name}: no matrix in {path}"
    return m


def annotation(path: Path, name: str) -> dict:
    hit = [r for r in (json.loads(line) for line in open(path) if name in line) if r["name"] == name]
    assert len(hit) == 1, f"{name}: {len(hit)} annotation records"
    return hit[0]


def codes_of(seq: bytes) -> np.ndarray:
    """Letters -> 0..3 for A, C, G, T (either case), 4 for anything else."""
    lut = np.full(256, 4, dtype=np.uint8)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
        lut[c + 32] = i                 # lower case
    return lut[np.frombuffer(seq, dtype=np.uint8)]


def scan_chromosome(codes: np.ndarray, plus: np.ndarray, minus: np.ndarray, thr: float):
    """(starts, strands, scores, placements scored per strand) of every match on one chromosome. `plus` and `minus`
    are (w, 5) score tables whose fifth column is -inf, so that a placement over a letter that is not A, C, G or T
    never reaches the threshold."""
    w = plus.shape[0]
    n = len(codes) - w + 1
    starts, strands, scores, scored = [], [], [], 0
    for a in range(0, max(n, 0), CHUNK):
        b = min(a + CHUNK, n)
        sp = np.zeros(b - a)
        sm = np.zeros(b - a)
        for j in range(w):                                 # one fixed order of summation: j = 0 .. w - 1
            c = codes[a + j: b + j]
            sp += plus[j][c]
            sm += minus[j][c]
        scored += int(np.isfinite(sp).sum())                # placements made of A, C, G and T only
        for s, strand in ((sp, "+"), (sm, "-")):
            k = np.flatnonzero(s >= thr)
            starts.append(k + a)
            strands.append(np.full(len(k), strand))
            scores.append(s[k])
    if not starts:
        return np.zeros(0, np.int64), np.zeros(0, "<U1"), np.zeros(0), scored
    return np.concatenate(starts).astype(np.int64), np.concatenate(strands), np.concatenate(scores), scored


def clusters(starts: np.ndarray, strands: np.ndarray, scores: np.ndarray, w: int):
    """(index of the site of every cluster, matches per cluster) for the matches of one chromosome. A match starts a
    new cluster when its start is >= the largest end so far; the site is the best score, ties to the smaller start,
    then to the plus strand."""
    order = np.lexsort((strands != "+", starts))           # by start, plus strand first
    s, e = starts[order], starts[order] + w
    new = np.ones(len(s), dtype=bool)
    if len(s) > 1:
        reach = np.maximum.accumulate(e)
        new[1:] = s[1:] >= reach[:-1]
    cid = np.cumsum(new) - 1
    best, size = [], np.bincount(cid)
    for c0, c1 in zip(np.flatnonzero(new), list(np.flatnonzero(new)[1:]) + [len(s)]):
        sub = order[c0:c1]
        best.append(sub[int(np.argmax(scores[sub]))])     # sub is in tie order; argmax takes the first
    return np.array(best, dtype=np.int64), size


def scan(genome: Path, pwms: Path, annotation_file: Path, table: Path) -> dict:
    """Every motif site of chr1-chr22 and chrX -> `table` (one row per locus, in genome order)."""
    pwm = read_pwm(pwms, MOTIF)
    ann = annotation(annotation_file, MOTIF)
    w = pwm.shape[0]
    assert w == ann["length"], "the matrix and its annotation disagree on the length"
    thr = float(ann["standard_thresholds"][PVALUE])
    centre_index = w // 2
    plus = np.concatenate([pwm, np.full((w, 1), -np.inf)], axis=1)
    rc = pwm[::-1, ::-1]                                   # position w-1-j, complement letter 3-b
    minus = np.concatenate([rc, np.full((w, 1), -np.inf)], axis=1)

    fasta = _fasta(genome)
    lengths = {c: len(fasta[c]) for c in CHROMS}
    rows, matches = [], 0
    for chrom in CHROMS:
        codes = codes_of(fasta[chrom][:].encode("ascii"))
        assert len(codes) == lengths[chrom]
        st, sd, sc, _ = scan_chromosome(codes, plus, minus, thr)
        best, size = clusters(st, sd, sc, w)
        site_start, site_strand, site_score = st[best], sd[best], sc[best]
        centre = np.where(site_strand == "+", site_start + centre_index, site_start + w - 1 - centre_index)
        o = np.argsort(site_start, kind="stable")
        for i in o:
            rows.append((chrom, int(site_start[i]), int(site_start[i]) + w, str(site_strand[i]),
                         f"{site_score[i]:.6f}", int(centre[i]), int(size[i])))
        matches += len(st)
        print(f"{MOTIF} {chrom}: {len(st):,} matches, {len(best):,} sites", flush=True)

    tmp = table.with_name(table.name + ".part")
    with open(tmp, "w") as f:
        f.write("\t".join(SITE_COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    tmp.rename(table)
    return {"threshold": thr, "width": w, "centre_index": centre_index, "chroms": CHROMS,
            "counts": {"matches": matches, "sites": len(rows)}}


# ------------------------------------------------------------------------------------------------ sample and measure
def u_of(chrom: str, centre: int, strand: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{chrom}:{centre}:{strand}".encode()).hexdigest()[:16], 16) / 2 ** 64


def measure(genome: Path, sites: Path, scan_info: dict, exclusion: Path, dnase_peaks: Path, dnase_signal: Path,
            table: Path) -> dict:
    """Exclusions, the sample, the windows and the accessibility measurements of the sampled sites -> `table`.
    Opens no ChIP-seq file. A position the signal track holds no value for counts as 0."""
    import pandas as pd
    try:
        import pyBigWig
    except ImportError as e:
        raise RuntimeError("NUC-14 needs pyBigWig (pip install pyBigWig; built with 0.3.24)") from e

    w = int(scan_info["width"])
    d = pd.read_csv(sites, sep="\t", dtype={"chrom": str, "strand": str, "score": str})
    assert len(d) == scan_info["counts"]["sites"]
    fasta = _fasta(genome)
    lengths = {c: len(fasta[c]) for c in scan_info["chroms"]}
    excl = read_bed(exclusion)
    peaks = read_bed(dnase_peaks)

    counts = {"sites": int(len(d))}
    keep = np.ones(len(d), dtype=bool)
    ex1 = np.zeros(len(d), dtype=bool)
    for c in d.chrom.unique():
        k = (d.chrom == c).to_numpy()
        ctr = d.centre.to_numpy()[k]
        ex1[k] = overlaps(excl, c, ctr - HALF, ctr + HALF + 1)
    counts["window overlaps the exclusion list"] = int(ex1.sum())
    keep &= ~ex1
    length = d.chrom.map(lengths).to_numpy()
    ex2 = keep & ((d.centre.to_numpy() - ACCESS_HALF < 0) | (d.centre.to_numpy() + ACCESS_HALF + 1 > length))
    counts["accessibility window past a chromosome end"] = int(ex2.sum())
    keep &= ~ex2
    windows = np.full(len(d), "", dtype=object)
    ex3 = np.zeros(len(d), dtype=bool)
    for c in d.chrom.unique():
        k = np.flatnonzero(keep & (d.chrom == c).to_numpy())
        if not len(k):
            continue
        seq = fasta[c][:].upper()
        for i in k:
            ctr = int(d.centre.iat[i])
            s = seq[ctr - HALF: ctr + HALF + 1]
            if d.strand.iat[i] == "-":
                s = s.translate(COMPLEMENT)[::-1]
            windows[i] = s
            ex3[i] = len(s) != 2 * HALF + 1 or set(s) - set("ACGT") != set()
        del seq
    counts["window holds a letter other than A, C, G, T"] = int(ex3.sum())
    keep &= ~ex3
    counts["eligible"] = int(keep.sum())

    elig = np.flatnonzero(keep)
    u = np.array([u_of(d.chrom.iat[i], int(d.centre.iat[i]), d.strand.iat[i]) for i in elig])
    order = np.argsort(u, kind="stable")
    pick = np.sort(elig[order[:N_SAMPLE]])                 # back in genome order
    u_pick = {int(i): float(x) for i, x in zip(elig[order[:N_SAMPLE]], u[order[:N_SAMPLE]])}
    counts["sampled"] = int(len(pick))
    counts["u_of_the_last_sampled"] = float(u[order[min(N_SAMPLE, len(order)) - 1]]) if len(order) else None

    s = d.iloc[pick].reset_index(drop=True)
    bw = pyBigWig.open(str(dnase_signal))
    feats = np.zeros((len(s), len(DNASE_FEATURES)))
    for c in s.chrom.unique():
        k = np.flatnonzero((s.chrom == c).to_numpy())
        ctr = s.centre.to_numpy()[k]
        st = s.start.to_numpy()[k]
        for row, (x, a) in enumerate(zip(ctr, st)):
            v = np.asarray(bw.values(c, int(x) - ACCESS_HALF, int(x) + ACCESS_HALF + 1, numpy=True), dtype=np.float64)
            v = np.nan_to_num(v, nan=0.0)
            o = int(a) - (int(x) - ACCESS_HALF)
            feats[k[row], 0] = np.log2(1.0 + v[o: o + w].mean())
            feats[k[row], 1] = np.log2(1.0 + v[ACCESS_HALF - HALF: ACCESS_HALF + HALF + 1].mean())
            feats[k[row], 2] = np.log2(1.0 + v.mean())
        feats[k, 3] = overlaps(peaks, c, st, st + w).astype(np.float64)
        feats[k, 4] = np.log10(1.0 + distance(peaks, c, ctr))
    bw.close()
    assert np.isfinite(feats).all() and (feats[:, :3] >= 0).all()

    tmp = table.with_name(table.name + ".part")
    with open(tmp, "w") as f:
        f.write("\t".join(SAMPLE_COLUMNS) + "\n")
        for i in range(len(s)):
            r = s.iloc[i]
            f.write("\t".join([r.chrom, str(int(r.start)), str(int(r.end)), r.strand, str(int(r.centre)), r.score,
                               repr(u_pick[int(pick[i])]), windows[pick[i]]]
                              + [f"{x:.6f}" for x in feats[i, :3]] + [str(int(feats[i, 3])), f"{feats[i, 4]:.6f}"]) + "\n")
    tmp.rename(table)
    return {"counts": counts}


def extract(paths: dict) -> dict:
    """The two extraction tables (motif sites, then the measured sample) under $BIOWSP_RAW/ctcf_occupancy/derived,
    built once; returns the threshold and the counts of both steps."""
    d = _raw("derived")
    d.mkdir(parents=True, exist_ok=True)
    info_path, sites, sample = d / "extract.json", d / "motif_sites.tsv", d / "sample_sites.tsv"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "scan" not in info or not sites.exists():
        info = {"scan": scan(paths["genome"], paths["H12CORE_pwms.txt"], paths["H12CORE_annotation.jsonl"], sites)}
        info_path.write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    if "measure" not in info or not sample.exists():
        info["measure"] = measure(paths["genome"], sites, info["scan"], paths[EXCLUSION], paths[DNASE_PEAKS],
                                  paths[DNASE_SIGNAL], sample)
        info_path.write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    return json.loads(info_path.read_text())


# ------------------------------------------------------------------------------------------------ the splits
def _encode(seqs: list[str], alphabet: str, length: int) -> np.ndarray:
    """Integer codes (n, length), -1 for padding and for any letter outside the alphabet."""
    lut = np.full(256, -1, dtype=np.int8)
    for i, c in enumerate(alphabet):
        lut[ord(c)] = i
    out = np.full((len(seqs), length), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        a = lut[np.frombuffer(s.upper().encode("ascii", "replace"), dtype=np.uint8)][:length]
        out[i, :len(a)] = a
    return out


def windows_to_codes(windows) -> np.ndarray:
    codes = _encode(list(windows), DNA, LENGTH)
    assert codes.shape == (len(windows), LENGTH) and (codes >= 0).all(), "a window holds a letter that is no base"
    return codes


def pwm_score_of_codes(codes: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The matrix's score of the match from the coded windows (offsets -10..9), summed over the motif's positions in
    the order 0..19, as the scan sums them."""
    lo = HALF - CENTRE_INDEX
    s = np.zeros(len(codes))
    for j in range(WIDTH):
        c = codes[:, lo + j].astype(np.intp)
        assert (c >= 0).all(), "a window position of the match is no base"
        s = s + W[j][c]
    return s


def design(codes: np.ndarray, access: np.ndarray) -> np.ndarray:
    """The input matrix: the one-hot window (offset -50 first; A, C, G, T within an offset), then the five
    accessibility measurements, as float32."""
    oh = (np.asarray(codes)[..., None] == np.arange(len(DNA))).astype(np.uint8)
    oh = oh.reshape(len(codes), LENGTH * len(DNA)).astype(np.float32)
    return np.concatenate([oh, np.asarray(access, dtype=np.float32)], axis=1)


def prepare_tf_motif_occupancy(out: Path) -> dict:
    import pandas as pd

    paths = download()
    info = extract(paths)
    scan_info, meas = info["scan"], info["measure"]
    assert scan_info["width"] == WIDTH and scan_info["centre_index"] == CENTRE_INDEX

    s = pd.read_csv(_raw("derived", "sample_sites.tsv"), sep="\t",
                    dtype={"chrom": str, "strand": str, "window": str}, float_precision="round_trip")
    assert len(s) == meas["counts"]["sampled"]
    codes = windows_to_codes(s.window.tolist())
    score = pwm_score_of_codes(codes, read_pwm(paths["H12CORE_pwms.txt"], MOTIF))
    # the window encodes the very match the scan found: its score equals the scan's, item by item
    assert np.allclose(score, s.score.to_numpy(np.float64), atol=5e-6, rtol=0), "a window is not its match"
    assert (score >= float(scan_info["threshold"]) - 5e-6).all()
    centre, start, end = (s[k].to_numpy(np.int64) for k in ("centre", "start", "end"))
    chrom, strand = s.chrom.to_numpy(str), s.strand.to_numpy(str)
    assert ((end - start) == WIDTH).all()
    assert (np.where(strand == "+", start + CENTRE_INDEX, start + WIDTH - 1 - CENTRE_INDEX) == centre).all()

    # the guard around block cuts, then the labels, then the blocks and the split
    guard = np.zeros(len(s), dtype=bool)
    for c in sorted(set(chrom)):
        k = chrom == c
        guard[k] = in_guard(c, centre[k])
    truth = read_bed(paths[TRUTH])
    amb = merge_beds([read_bed(paths[a]) for a in AMBIGUITY])
    pos, ambiguous = np.zeros(len(s), bool), np.zeros(len(s), bool)
    for c in sorted(set(chrom)):
        k = np.flatnonzero(chrom == c)
        pos[k] = overlaps(truth, c, start[k], end[k])
        ambiguous[k] = ~pos[k] & overlaps(amb, c, start[k], end[k])
    flow = {"sites of the universe (one per locus)": scan_info["counts"]["sites"],
            **{f"left out by the extractor: {k}": v for k, v in meas["counts"].items()
               if k not in ("sites", "eligible", "sampled", "u_of_the_last_sampled")},
            "eligible": meas["counts"]["eligible"], "sampled": int(len(s)),
            f"within {GUARD // 1000} kb of a cut between two blocks": int(guard.sum())}
    labelled = ~guard
    flow["labelled"] = int(labelled.sum())
    flow["occupied"] = int((labelled & pos).sum())
    flow["ambiguous (left out)"] = int((labelled & ambiguous).sum())
    flow["not occupied"] = int((labelled & ~pos & ~ambiguous).sum())
    keep = labelled & ~ambiguous
    flow["retained"] = int(keep.sum())
    assert flow["retained"] == flow["occupied"] + flow["not occupied"]
    block = np.array([block_of(c, int(x)) for c, x in zip(chrom, centre)])
    part = np.array([split_of(b) for b in block])
    y = pos.astype(np.int64)
    X = design(codes, s[DNASE_FEATURES].to_numpy(np.float64))
    assert X.shape[1] == len(FEATURES) and np.isfinite(X).all()

    out.mkdir(parents=True, exist_ok=True)
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    per, ids = {}, {}
    for split in ("train", "dev", "test"):
        k = keep & (part == split)
        np.savez_compressed(out / f"{split}.npz", X=X[k], y=y[k], group=block[k].astype(str),
                            chrom=chrom[k], centre=centre[k], start=start[k], end=end[k], strand=strand[k],
                            seq=codes[k], motif_score=score[k], u=s.u.to_numpy(np.float64)[k])
        ids[split] = {f"{c}:{x}:{t}" for c, x, t in zip(chrom[k], centre[k], strand[k])}
        sub = pd.DataFrame({"block": block[k], "y": y[k], "chrom": chrom[k]})
        nb = sub.groupby("block").y.agg(["size", "mean"])
        per[split] = {"n": int(k.sum()), "units": int(len(nb)), "positive": int(y[k].sum()),
                      "classes": {c: int((y[k] == i).sum()) for i, c in enumerate(CLASSES)},
                      "chromosomes": int(sub.chrom.nunique()),
                      "sites_per_block": {"min": int(nb["size"].min()), "median": float(nb["size"].median()),
                                          "max": int(nb["size"].max())},
                      "ambiguous_left_out": int((labelled & ambiguous & (part == split)).sum()),
                      "guard_left_out": int((guard & (part == split)).sum()),
                      "minus_strand": int((strand[k] == "-").sum())}
        if split == "train":
            per[split]["prevalence"] = round(float(y[k].mean()), 6)
            per[split]["blocks_with_both_classes"] = int(((nb["mean"] > 0) & (nb["mean"] < 1)).sum())
    assert not (ids["train"] & ids["dev"]) and not (ids["train"] & ids["test"]) and not (ids["dev"] & ids["test"])
    tr = keep & (part == "train")
    pct = {f: [float(v) for v in np.percentile(X[tr][:, i], [1, 50, 99])] for i, f in enumerate(FEATURES)}
    ann = annotation(paths["H12CORE_annotation.jsonl"], MOTIF)
    return {
        "task": "NUC-14",
        "source": {"name": f"ENCODE portal (https://www.encodeproject.org): the {FACTOR} TF ChIP-seq experiment of "
                           f"{CELL} ({CHIP}, Bernstein lab, Broad) and the DNase-seq experiment of {CELL} ({DNASE}, "
                           "Stamatoyannopoulos lab, UW), GRCh38 files of their default analyses; the ENCODE exclusion "
                           f"list for GRCh38 ({EXCLUSION}); the GRCh38 no-alt analysis set; HOCOMOCO v12 CORE",
                   "files": {**{f"{a}.{ext}": {"url": ENCODE_URL.format(acc=a, ext=ext), "sha256": sha}
                                for a, (ext, sha) in ENCODE_FILES.items()},
                             **{n: {"url": f"{HOCOMOCO_URL}/{rel}", "sha256": sha}
                                for n, (rel, sha) in HOCOMOCO_FILES.items()},
                             GENOME: {"url": GENOME_URL, "sha256": GENOME_SHA256}},
                   "terms": "ENCODE: free use, citing the consortium, the producing laboratories and the accessions; "
                            "HOCOMOCO v12: WTFPL (download page), CC BY 4.0 (Zenodo record 10012938)"},
        "motif": {"name": MOTIF, "collection": "HOCOMOCO v12 CORE (Vorontsov et al. 2024, Nucleic Acids Res "
                                               "52:D154, doi:10.1093/nar/gkad1077)",
                  "quality": ann["quality"], "datatype": ann["datatype"], "subtype_order": ann["subtype_order"],
                  "consensus": ann["consensus"], "width": WIDTH,
                  "origin": {"dataset": ann["original_motif"]["origin"], "species": ann["original_motif"]["species"],
                             "what": "the ChIP-seq peak set (GTRD) HOCOMOCO derived the matrix from; not a PC-3 experiment"},
                  "pvalue": PVALUE, "threshold": float(scan_info["threshold"])},
        "label": "1 (occupied) if the motif match [start, end) overlaps a peak of the conservative IDR thresholded "
                 f"peaks of {CHIP} ({TRUTH}) by at least 1 bp; ambiguous (left out) if not, but it overlaps a peak "
                 "of any other GRCh38 peak file of the experiment (" + ", ".join(AMBIGUITY) + ") by at least 1 bp; "
                 "0 (not_occupied) otherwise",
        "flow": flow,
        "n": int(keep.sum()), "classes": CLASSES, "split": per, "split_rule": SPLIT_RULE,
        "unit": "genomic block", "units": int(len(set(block[keep]))),
        "blocks": {"size": BLOCK, "guard": GUARD, "train_below": TRAIN, "dev_below": DEV, "seed": SEED,
                   "blocks_of_chr1_to_22_and_X": int(sum(n_blocks(c) for c in GRCH38 if c != "chrY")),
                   "blocks_with_a_retained_site": int(len(set(block[keep])))},
        "features": FEATURES, "n_features": len(FEATURES), "feature_train_p01_p50_p99": pct,
        "input": {"sequence": f"the {LENGTH} bp of GRCh38 centred on the site, read 5' to 3' on the strand of the "
                              f"match; offset 0 is position {CENTRE_INDEX} (0-based) of the motif, so the match "
                              f"occupies offsets {-CENTRE_INDEX}..{WIDTH - 1 - CENTRE_INDEX}; pos_k_B = 1 if the "
                              "letter at offset k is B",
                  "accessibility": {f: {"meaning": DNASE_TEXT[f][0], "unit": DNASE_TEXT[f][1]} for f in DNASE_FEATURES},
                  "signal_track": f"{DNASE_SIGNAL}, read-depth normalized signal, biological replicate 1; a position "
                                  "without a value counts 0",
                  "peaks": f"{DNASE_PEAKS}, peaks, biological replicate 1, merged where they overlap",
                  "missing": "none: every window is made of A, C, G and T; the signal has no missing value by "
                             "construction (no value = 0)",
                  "fitted_on_data": "nothing: fixed transforms (log2(1 + x), log10(1 + d))"},
        "not_inputs": ["the motif's score", "the ChIP-seq signal and peaks of any experiment",
                       "the coordinates, the chromosome, the strand", "the DNase-seq footprints, hotspots and the "
                       "second replicate"],
        "stored_not_inputs": ["chrom", "centre", "start", "end", "strand", "seq", "motif_score", "u"],
        "seed": SEED}


PREPARE = {"NUC-14": prepare_tf_motif_occupancy}
