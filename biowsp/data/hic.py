"""Chromatin-contact tasks built from Hi-C data, on hg19 (GRCh37).

3DG-01 `ctcf_loop_pairing`, from the in situ Hi-C of GM12878 (Rao et al. 2014, GEO GSE63525). One item is an
unordered pair of independent CTCF peak summits on one autosome, 20 kb to 2 Mb apart (inclusive), both in a 5 kb
bin whose published KR normalization factor (MAPQ >= 30) is finite and positive. The peaks are ENCODE
ENCFF710VEH (GM12878 CTCF ChIP-seq, optimal IDR thresholded peaks, hg19).
Label 1 `called_loop`: the published HiCCUPS loop list has a call whose two anchor intervals hold exactly one
summit each, and this is the pair; 0 `not_called`: no call maps to the pair. Every pair that a call with several
summits in an anchor could mean is left out; a call with no summit in an anchor makes no pair. The mapping is done
on all usable summits, before the KR and distance restrictions.

Inputs (14): log10 summit distance; log1p of both peaks' ENCODE signalValue and their minimum; the score, strand
and masks of the best match of an exact log-odds scan of each peak interval of the hg19 sequence with the JASPAR
MA0139.1 CTCF matrix (uniform background, total pseudocount 0.1, p <= 1e-4 per position and strand from the exact
null distribution of the lattice-rounded score). Nothing is fitted.

Split by whole chromosome: dev chr3, 8, 16, 21; test chr2, 6, 12, 18, 22; train the other thirteen autosomes.
Dev and test keep every candidate pair; train keeps every called pair and the not-called pairs selected by a keyed
hash of the pair id (1 in 20, sample_weight 20).

3DG-03 `enhancer_promoter_contact`, from the promoter-capture Hi-C of human monocytes (Javierre et al.
2016), is prepared in `_pchic` with the same chromosome split.
"""
from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import itertools
import json
import tarfile
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file
from ._pchic import prepare_enhancer_promoter_contact

SOURCE = "hic"
SPLITS = ("train", "dev", "test")
CLASSES = ["not_called", "called_loop"]

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/"
LOOPS = ("GSE63525_GM12878_primary+replicate_HiCCUPS_looplist_with_motifs.txt.gz",
         GEO + "GSE63525_GM12878_primary%2Breplicate_HiCCUPS_looplist_with_motifs.txt.gz",
         "d1915cfb93aae7076d228f68b9e9a876fbcd563093fcebfc7ea4c4b8fe5ab1a7")
PEAKS = ("ENCFF710VEH.bed.gz", "https://www.encodeproject.org/files/ENCFF710VEH/@@download/ENCFF710VEH.bed.gz",
         "fc25614c74e88c38ef2b49da95a291dfe5f253eb16f69a50c33389da1655f11f")
MATRIX = ("MA0139.1.jaspar", "https://jaspar.elixir.no/api/v1/matrix/MA0139.1.jaspar",
          "620a615d5b2c106e80c2e2cb41fac72c0d516e1c186c54e61295e5752dcebd83")
HG19 = ("hg19.fa.gz", "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz",
        "ac73947d38df63ccb00724520a5c31d880c1ca423702ca7ccb7e6c2182a362d9")
# 23 GB; only the 5 kb MAPQ >= 30 KR vectors of the autosomes are kept (read as a stream unless the archive is in
# the raw folder). The digest is of the whole archive.
KR_ARCHIVE = ("GSE63525_GM12878_combined_intrachromosomal_contact_matrices.tar.gz",
              GEO + "GSE63525_GM12878_combined_intrachromosomal_contact_matrices.tar.gz",
              "20b74475f4547d49e2c1a630fe92b9cf5fdd28e654b870760f31e2ff8dd7c9b9")
MOTIF_HITS_SHA256 = "ce46a9bfbcdfc5e79ab9b7b91ad0101a5611299b9f1e587256e7b852df6ae09e"   # the scan behind the splits

AUTOSOMES = tuple(str(i) for i in range(1, 23))
DEV_CHROMS = ("3", "8", "16", "21")
TEST_CHROMS = ("2", "6", "12", "18", "22")
KR_BIN = 5000
MAPQ = "MAPQGE30"
DISTANCE = (20_000, 2_000_000)                  # inclusive, between summits
STRATA = (20_000, 50_000, 100_000, 250_000, 500_000, 2_000_000)
NEGATIVE_KEEP = 20                              # 1 in 20 not-called training pairs
# The fixed hash key of the published splits: its exact bytes decide every split.
SAMPLE_KEY = bytes.fromhex("62696f7773702d7031302d33646730312d76322d3230323631313135")

FEATURES = ["log10_distance_bp", "occupancy_left", "occupancy_right", "occupancy_min",
            "motif_bits_left", "motif_bits_right", "motif_bits_min",
            "motif_orientation_left", "motif_orientation_right", "convergent_orientation",
            "motif_absent_left", "motif_absent_right",
            "motif_orientation_tied_left", "motif_orientation_tied_right"]
NEVER_INPUTS = [
    "the loop file's own motif columns (motif_x1/x2, sequence_1/2, orientation_1/2, uniqueness_1/2): they were "
    "localized inside discovered anchors and encode the target",
    "the loop file's observed and expected counts, its four FDRs, num_collapsed, centroid1/2 and radius",
    "the KR normalization factors themselves (an input-QC restriction, not a feature)",
    "the genomic coordinates, the chromosome, the pair identifier and the split",
    "any contact matrix, any other cell type and any other loop callset"]
SPLIT_RULE = ("whole GRCh37/hg19 autosomes, shared with 3DG-03: dev chr3, 8, 16, 21; test chr2, 6, 12, 18, 22; "
              "train the remaining thirteen autosomes. Every candidate pair of a chromosome is in that chromosome's "
              "split, so no anchor and no pair is shared between splits.")

# the motif scan
ALPHABET = "ACGT"
BACKGROUND = np.full(4, 0.25)
PSEUDO = 0.1            # a total pseudocount, spread over the bases by `BACKGROUND` (FIMO's --motif-pseudo default)
SCALE = 1024            # the p-value lattice: 1/1024 bit per step, a power of two
PVALUE = 1e-4
CODE = np.full(256, -1, dtype=np.int8)
for _i, _b in enumerate(ALPHABET):
    CODE[ord(_b)] = _i
    CODE[ord(_b.lower())] = _i


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def split_of(chrom: str) -> str:
    """The fixed whole-chromosome split (shared with 3DG-03)."""
    if chrom not in AUTOSOMES:
        raise ValueError(f"{chrom} is not an autosome of this task's universe")
    return "dev" if chrom in DEV_CHROMS else "test" if chrom in TEST_CHROMS else "train"


def stratum_of(distance: np.ndarray) -> np.ndarray:
    """The index of the fixed distance stratum of each pair (`STRATA`, left-closed, last right-closed)."""
    return np.clip(np.searchsorted(np.asarray(STRATA[1:-1]), np.asarray(distance), side="right"), 0,
                   len(STRATA) - 2)


def keep_negative(pair_id: str) -> bool:
    """The 1-in-`NEGATIVE_KEEP` training sample of not-called pairs: a keyed hash of the pair id alone."""
    digest = hashlib.blake2b(pair_id.encode(), key=SAMPLE_KEY, digest_size=8).digest()
    return int.from_bytes(digest, "big") % NEGATIVE_KEEP == 0


# ------------------------------------------------------------------------------------------------ the sources
def read_peaks(path: Path) -> dict[str, list[tuple[int, float]]]:
    """Every usable peak of every chromosome, `{chrom: [(summit, signalValue), ...]}`: ten-column narrowPeak, a
    half-open interval and a summit offset strictly inside it (an offset equal to the interval length is left out,
    not clamped)."""
    peaks: dict[str, list[tuple[int, float]]] = defaultdict(list)
    with gzip.open(path, "rt") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 10:
                raise ValueError("expected ten-column narrowPeak")
            lo, hi, offset = int(row[1]), int(row[2]), int(row[9])
            if not 0 <= lo < hi:
                raise ValueError("invalid peak interval")
            if not 0 <= offset < hi - lo:
                continue
            peaks[row[0].removeprefix("chr")].append((lo + offset, float(row[6])))
    return dict(peaks)


def read_loops(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def map_calls(loops: list[dict], peaks: dict[str, list[int]],
              minimum: int = DISTANCE[0], maximum: int = DISTANCE[1]) -> dict:
    """Map the published calls to summit pairs, before any KR or distance restriction of the sites.

    A call with exactly one summit in each anchor interval maps to that pair (if it is `minimum`..`maximum`
    apart); a call with more than one summit in an interval makes every pair it could mean ambiguous, and
    ambiguity wins over a unique mapping of another call. A call with no summit in an interval maps to nothing.
    """
    if not 0 < minimum <= maximum:
        raise ValueError("invalid distance window")
    by_chrom: dict[str, set[int]] = defaultdict(set)
    for c, values in peaks.items():
        by_chrom[c.removeprefix("chr")].update(values)
    sites = {c: sorted(values) for c, values in by_chrom.items()}
    unique: set = set()
    ambiguous: set = set()
    census: Counter = Counter()
    for r in loops:
        census["source_loops"] += 1
        c, other = r["chr1"].removeprefix("chr"), r["chr2"].removeprefix("chr")
        if c != other or c not in AUTOSOMES:
            census["outside_cis_autosomes"] += 1
            continue
        census["cis_autosomal_loops"] += 1
        values = sites.get(c, [])
        x1, x2, y1, y2 = (int(r[k]) for k in ("x1", "x2", "y1", "y2"))
        if not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("invalid loop interval")
        a = values[bisect.bisect_left(values, x1):bisect.bisect_left(values, x2)]
        b = values[bisect.bisect_left(values, y1):bisect.bisect_left(values, y2)]
        if not a or not b:
            census["outside_independent_ctcf_universe"] += 1
            continue
        is_ambiguous = len(a) != 1 or len(b) != 1
        census["multiple_summit_mapping" if is_ambiguous else "one_to_one_mapping"] += 1
        eligible = set()
        for u, v in itertools.product(a, b):
            lo, hi = sorted((u, v))
            if minimum <= hi - lo <= maximum:
                eligible.add((c, lo, hi))
        if not eligible:
            census["mapped_but_outside_distance_window"] += 1
        (ambiguous if is_ambiguous else unique).update(eligible)
    census["unique_and_ambiguous_overlap_pairs"] = len(unique & ambiguous)
    unique -= ambiguous
    census["unambiguous_positive_pairs"] = len(unique)
    census["ambiguous_pairs"] = len(ambiguous)
    return {"positive": unique, "ambiguous": ambiguous, "census": dict(census)}


def label_of(pair: tuple[str, int, int], mapped: dict) -> int | None:
    """1 if a published call maps uniquely to the pair, None if it is ambiguous (left out), else 0."""
    if pair in mapped["ambiguous"]:
        return None
    return 1 if pair in mapped["positive"] else 0


def kr_mask(folder: Path) -> dict[str, np.ndarray]:
    """The published MAPQ >= 30 5 kb KR factors of every autosome."""
    return {c: np.loadtxt(folder / f"chr{c}_5kb.KRnorm", dtype=np.float64) for c in AUTOSOMES}


def read_motif_hits(path: Path) -> dict[tuple[str, int], dict]:
    """The motif scan, keyed by `(chrom, summit)`. Where two peaks share a summit position the stronger peak's hit
    is used (higher signalValue, then the smaller interval start)."""
    rows = {}
    with open(path) as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            key = (r["chrom"], int(r["summit"]))
            hit = {"has": int(r["has_hit"]), "bits": float(r["score_bits"]), "strand": r["strand"],
                   "tied": int(r["orientation_tied"]), "signal": float(r["signal"]),
                   "start": int(r["start"])}
            if key in rows:
                old = rows[key]
                if (hit["signal"], -hit["start"]) <= (old["signal"], -old["start"]):
                    continue
            rows[key] = hit
    return rows


def candidate_sites(peaks: dict, kr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The sites of the candidate universe: autosomal, KR-valid, identical summit positions collapsed."""
    sites = {}
    for c in AUTOSOMES:
        v = kr[c]
        keep = []
        for summit, _signal in peaks.get(c, []):
            b = summit // KR_BIN
            if b >= len(v):
                continue
            if np.isfinite(v[b]) and v[b] > 0:
                keep.append(summit)
        sites[c] = np.unique(np.asarray(keep, dtype=np.int64))
    return sites


def candidate_pairs(sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every cis pair of one chromosome's sites at `DISTANCE` apart, inclusive: `(left, right)`, left < right."""
    lo = np.searchsorted(sites, sites + DISTANCE[0], side="left")
    hi = np.searchsorted(sites, sites + DISTANCE[1], side="right")
    counts = np.maximum(hi - lo, 0)
    left = np.repeat(sites, counts)
    right = np.concatenate([sites[lo[i]:hi[i]] for i in range(len(sites)) if counts[i] > 0]) if counts.any() \
        else np.zeros(0, dtype=sites.dtype)
    return left, right


# ------------------------------------------------------------------------------------------------ KR vectors
class _Hashing:
    """A byte stream that hashes everything read through it."""

    def __init__(self, f):
        self.f, self.sha = f, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        b = self.f.read(n)
        self.sha.update(b)
        return b


def kr_vectors() -> Path:
    """`chrN_5kb.KRnorm` (MAPQ >= 30) of every autosome, taken out of GSE63525's GM12878 intrachromosomal-matrix
    archive. The archive is read as a stream from GEO unless it is already in the raw folder."""
    folder = _raw("derived", "krnorm_5kb_mapqge30")
    want = {f"chr{c}_5kb.KRnorm" for c in AUTOSOMES}
    if all((folder / f).is_file() for f in want):
        return folder
    name, url, sha = KR_ARCHIVE
    local = _raw(name)
    part = folder.with_name(folder.name + ".part")
    part.mkdir(parents=True, exist_ok=True)
    src = open(local, "rb") if local.is_file() else \
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "biowsp"}))
    reader = _Hashing(src)
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            for member in tar:
                p = member.name.split("/")
                if (member.isfile() and len(p) >= 4 and p[-1] in want and p[-2] == MAPQ
                        and p[-3] == p[-1].split("_")[0] and p[-4] == "5kb_resolution_intrachromosomal"):
                    (part / p[-1]).write_bytes(tar.extractfile(member).read())
        while reader.read(1 << 20):          # the rest of the stream, so that the digest covers the whole archive
            pass
    finally:
        src.close()
    if reader.sha.hexdigest() != sha:
        raise ValueError(f"{name}: sha256 differs from the published archive ({sha[:12]}...); download it with "
                         f"`curl -L -o {local} {url}` and run again")
    missing = sorted(f for f in want if not (part / f).is_file())
    if missing:
        raise ValueError(f"{name}: no member for {missing}")
    folder.mkdir(parents=True, exist_ok=True)
    for f in want:
        (part / f).replace(folder / f)
    return folder


# ------------------------------------------------------------------------------------------------ the motif scan
def scan_peaks(path: Path) -> list[dict]:
    """The usable autosomal peaks the motif scan reads, in (chromosome, start, end) order."""
    peaks: list[dict] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            row = line.rstrip("\n").split("\t")
            if len(row) != 10:
                raise ValueError(f"expected ten-column narrowPeak, got {len(row)}")
            chrom, lo, hi, offset = row[0].removeprefix("chr"), int(row[1]), int(row[2]), int(row[9])
            if not 0 <= lo < hi:
                raise ValueError(f"invalid peak interval {row[0]}:{lo}-{hi}")
            if not 0 <= offset < hi - lo:
                continue
            if chrom not in AUTOSOMES:
                continue
            peaks.append({"chrom": chrom, "start": lo, "end": hi, "summit": lo + offset,
                          "signal": float(row[6]), "qvalue": float(row[8])})
    peaks.sort(key=lambda p: (AUTOSOMES.index(p["chrom"]), p["start"], p["end"]))
    ids = [peak_id(p) for p in peaks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate peak intervals in the narrowPeak file")
    return peaks


def peak_id(peak: dict) -> str:
    return f"{peak['chrom']}:{peak['start']}-{peak['end']}"


def extract_sequences(peaks: list[dict], stream, path: Path) -> None:
    """Write each peak interval's sequence (upper-cased) from a FASTA byte stream to the gzipped FASTA `path`."""
    by_chrom: dict[str, list[dict]] = defaultdict(list)
    for p in peaks:
        by_chrom[p["chrom"]].append(p)
    wanted = set(by_chrom)
    lengths: dict[str, int] = {}
    written = 0
    name: str | None = None
    buf: list[bytes] = []
    keep = False
    handle = gzip.open(path, "wt")

    def flush() -> None:
        nonlocal written
        if not keep:
            return
        seq = b"".join(buf).upper()
        if len(seq) != lengths[name]:
            raise ValueError(f"{name}: buffered {len(seq)} of {lengths[name]} bases")
        for p in by_chrom[name]:
            if p["end"] > len(seq):
                raise ValueError(f"{peak_id(p)} runs past the end of {name} ({len(seq)} bp): wrong assembly")
            handle.write(f">{peak_id(p)}\n{seq[p['start']:p['end']].decode('ascii')}\n")
            written += 1

    try:
        for line in stream:
            if line[:1] == b">":
                flush()
                buf = []
                name = line[1:].split()[0].decode()
                if name in lengths:
                    raise ValueError(f"the FASTA stream repeats the record {name}")
                lengths[name] = 0
                keep = name.removeprefix("chr") in wanted and name.startswith("chr")
                if keep:
                    by_chrom[name] = by_chrom[name.removeprefix("chr")]
            else:
                line = line.strip()
                if name is None:
                    raise ValueError("the FASTA stream starts with sequence, not a header")
                lengths[name] += len(line)
                if keep:
                    buf.append(line)
        flush()
    finally:
        handle.close()
    if written != len(peaks):
        missing = sorted({p["chrom"] for p in peaks} - {c.removeprefix("chr") for c in lengths})
        raise ValueError(f"wrote {written} of {len(peaks)} peak sequences; chromosomes not in the stream: {missing}")


def read_sequences(path: Path) -> dict[str, str]:
    """The extracted peak sequences, by peak id."""
    seqs: dict[str, str] = {}
    key = None
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                key = line[1:].strip()
                if key in seqs:
                    raise ValueError(f"duplicate peak id in the extracted sequences: {key}")
                seqs[key] = ""
            else:
                seqs[key] += line.strip()
    return seqs


def read_pfm(path: Path) -> tuple[str, np.ndarray]:
    """A JASPAR-format count matrix: `(name, counts)` with `counts` of shape (4, L) in A, C, G, T order."""
    name = ""
    rows: dict[str, list[float]] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            name = line[1:].strip()
            continue
        base, rest = line.split(None, 1)
        if base not in ALPHABET:
            raise ValueError(f"unexpected matrix row {base!r}")
        rows[base] = [float(v) for v in rest.strip().lstrip("[").rstrip("]").split()]
    if sorted(rows) != sorted(ALPHABET):
        raise ValueError(f"the matrix must have one row per base, got {sorted(rows)}")
    counts = np.array([rows[b] for b in ALPHABET], dtype=np.float64)
    if counts.shape[1] < 1 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("a count matrix must be finite, non-negative and non-empty")
    return name, counts


def log_odds(counts: np.ndarray, pseudo: float = PSEUDO, bg: np.ndarray = BACKGROUND) -> np.ndarray:
    """The log2 odds score matrix in bits: `log2(((c + pseudo * bg) / (N + pseudo)) / bg)`, column by column."""
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=0, keepdims=True)
    p = (counts + pseudo * bg[:, None]) / (totals + pseudo)
    return np.log2(p / bg[:, None])


def reverse_complement(scores: np.ndarray) -> np.ndarray:
    """The matrix that scores the reverse complement of a window read 5'->3'."""
    return scores[::-1, ::-1].copy()


def quantize(scores: np.ndarray, mode: str) -> np.ndarray:
    """The score matrix on the 1/SCALE-bit lattice: `ceil` is >= the real score, `floor` is <=."""
    v = np.asarray(scores, dtype=np.float64) * SCALE
    return np.asarray(np.ceil(v) if mode == "ceil" else np.floor(v), dtype=np.int64)


def null_pmf(ints: np.ndarray) -> tuple[int, np.ndarray]:
    """The exact distribution of a window's lattice score under i.i.d. uniform bases: the convolution of the
    per-column four-point distributions. Returns `(offset, pmf)` with `pmf[k] = P[score == offset + k]`."""
    ints = np.asarray(ints, dtype=np.int64)
    if ints.shape[0] != 4:
        raise ValueError("the score matrix must have four rows")
    pmf = np.ones(1)
    offset = 0
    for j in range(ints.shape[1]):
        col = ints[:, j]
        lo, hi = int(col.min()), int(col.max())
        new = np.zeros(len(pmf) + hi - lo)
        for b in range(4):
            shift = int(col[b]) - lo
            new[shift:shift + len(pmf)] += 0.25 * pmf
        pmf, offset = new, offset + lo
    return offset, pmf


def _tail(offset: int, pmf: np.ndarray, value: int) -> float:
    """`P[score >= value]` in lattice units, from an exact pmf."""
    k = value - offset
    if k <= 0:
        return float(pmf.sum())
    if k >= len(pmf):
        return 0.0
    return float(pmf[k:].sum())


def threshold(scores: np.ndarray, p: float = PVALUE) -> dict:
    """The score threshold in bits for a per-position, per-strand p-value of at most `p`: the smallest lattice
    value whose exact tail on the `ceil` lattice (>= the real score for every sequence) is at most `p`; the
    `floor` lattice gives a lower bound on the same tail."""
    up, down = quantize(scores, "ceil"), quantize(scores, "floor")
    off_u, pmf_u = null_pmf(up)
    off_d, pmf_d = null_pmf(down)
    tail = np.concatenate([pmf_u[::-1].cumsum()[::-1], [0.0]])      # tail[k] = P[score >= off_u + k]
    k = int(np.argmax(tail <= p))
    if tail[k] > p:
        raise ValueError("no lattice value reaches the requested p-value")
    t = off_u + k
    return {"pvalue": p, "scale_per_bit": SCALE, "pseudocount_total": PSEUDO,
            "background": BACKGROUND.tolist(), "length": int(scores.shape[1]),
            "threshold_lattice": int(t), "threshold_bits": t / SCALE,
            "null_tail_at_threshold_upper": _tail(off_u, pmf_u, t),
            "null_tail_at_threshold_lower": _tail(off_d, pmf_d, t),
            "null_tail_one_step_below_upper": _tail(off_u, pmf_u, t - 1),
            "max_score_bits": float(scores.max(axis=0).sum()),
            "min_score_bits": float(scores.min(axis=0).sum())}


def scan_sequences(seqs: dict[str, str], scores: np.ndarray, thr_bits: float) -> list[dict]:
    """The best hit of every peak. A window counts only if it lies entirely inside the peak interval and holds no
    non-ACGT base. The best window has the highest float64 score, then the smallest start, then the + strand;
    `orientation_tied` says the maximum was reached on both strands, `has_hit` that it reached the threshold."""
    L = scores.shape[1]
    keys = list(seqs)
    codes = np.concatenate([CODE[np.frombuffer(seqs[k].encode("ascii"), dtype=np.uint8)] for k in keys])
    starts, offset = {}, 0
    for k in keys:
        starts[k] = offset
        offset += len(seqs[k])
    n = len(codes) - L + 1
    if n <= 0:
        raise ValueError("the concatenated peak sequence is shorter than the motif")
    idx = np.where(codes >= 0, codes, 4).astype(np.int64)
    out = []
    for matrix, strand in ((scores, "+"), (reverse_complement(scores), "-")):
        padded = np.vstack([matrix, np.zeros((1, L))])
        acc = np.zeros(n)
        bad = np.zeros(n, dtype=np.int32)
        for j in range(L):
            col = idx[j:j + n]
            acc += padded[col, j]
            bad += (col == 4)
        out.append((strand, acc, bad))
    hits = []
    for k in keys:
        lo, length = starts[k], len(seqs[k])
        counts = {"+": 0, "-": 0}
        invalid = 0
        windows = max(0, length - L + 1)
        per: dict[str, dict] = {}
        for strand, acc, bad in out:
            if windows == 0:
                continue
            a = acc[lo:lo + windows]
            ok = bad[lo:lo + windows] == 0
            invalid = int((~ok).sum())
            if not ok.any():
                continue
            counts[strand] = int(((a >= thr_bits) & ok).sum())
            masked = np.where(ok, a, -np.inf)
            i = int(np.argmax(masked))
            per[strand] = {"score": float(masked[i]), "start": i}
        best = None
        if per:
            top = max(v["score"] for v in per.values())
            reached = [s for s, v in per.items() if v["score"] == top]
            strand = sorted(reached, key=lambda s: (per[s]["start"], s != "+"))[0]
            best = {"score": top, "start": per[strand]["start"], "strand": strand, "tied": len(reached) > 1}
        has = best is not None and best["score"] >= thr_bits
        hits.append({
            "peak": k, "scanned_windows": windows, "invalid_windows": invalid,
            "has_hit": int(has),
            "score_bits": float(best["score"]) if has else 0.0,
            "strand": (best["strand"] if has else "."),
            "hit_start": (int(best["start"]) if has else -1),
            "orientation_tied": int(bool(has and best["tied"])),
            "hits_plus": counts["+"], "hits_minus": counts["-"]})
    return hits


def write_scan(hits: list[dict], peaks: list[dict], path: Path) -> dict:
    """`motif_hits.tsv` in peak order; returns the per-peak census."""
    by_id = {h["peak"]: h for h in hits}
    columns = ["peak", "chrom", "start", "end", "summit", "signal", "has_hit", "score_bits", "strand",
               "hit_genomic_start", "orientation_tied", "hits_plus", "hits_minus", "scanned_windows",
               "invalid_windows"]
    lines = ["\t".join(columns)]
    census: Counter = Counter()
    for p in peaks:
        h = by_id[peak_id(p)]
        start = p["start"] + h["hit_start"] if h["has_hit"] else -1
        lines.append("\t".join(str(v) for v in [
            peak_id(p), p["chrom"], p["start"], p["end"], p["summit"], f"{p['signal']:.6g}", h["has_hit"],
            f"{h['score_bits']:.6f}", h["strand"], start, h["orientation_tied"], h["hits_plus"], h["hits_minus"],
            h["scanned_windows"], h["invalid_windows"]]))
        census["peaks"] += 1
        census["with_hit"] += h["has_hit"]
        census["without_hit"] += 1 - h["has_hit"]
        census["orientation_tied"] += h["orientation_tied"]
        census["strand_plus"] += h["strand"] == "+"
        census["strand_minus"] += h["strand"] == "-"
        census["too_short_to_scan"] += h["scanned_windows"] == 0
        census["with_invalid_window"] += h["invalid_windows"] > 0
    path.write_text("\n".join(lines) + "\n")
    return dict(census)


def motif_scan(peaks_path: Path, matrix_path: Path, genome: Path | None = None) -> tuple[Path, dict]:
    """Scan every usable autosomal peak interval of hg19 with the CTCF matrix; `(motif_hits.tsv, record)`.

    The peak sequences are extracted once from hg19.fa.gz (downloaded into $BIOWSP_RAW/genomes unless `genome` is
    given); the loop file is never read here."""
    folder = _raw("derived", "ctcf_motif")
    hits_path, record_path = folder / "motif_hits.tsv", folder / "scan.json"
    if hits_path.is_file() and record_path.is_file():
        return hits_path, json.loads(record_path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    peaks = scan_peaks(peaks_path)
    seq_path = folder / "sequences.fa.gz"
    if not seq_path.is_file():
        if genome is None:
            genome = fetch(HG19[1], raw("genomes", HG19[0]), HG19[2])
        part = folder / "sequences.fa.gz.part"
        with gzip.open(genome, "rb") as stream:
            extract_sequences(peaks, stream, part)
        part.replace(seq_path)
    name, counts = read_pfm(matrix_path)
    scores = log_odds(counts)
    thr = threshold(scores)
    seqs = read_sequences(seq_path)
    if sorted(seqs) != sorted(peak_id(p) for p in peaks):
        raise ValueError("the extracted sequences are not the usable autosomal peak universe")
    census = write_scan(scan_sequences(seqs, scores, thr["threshold_bits"]), peaks, hits_path)
    if sha256_file(hits_path) != MOTIF_HITS_SHA256:
        warnings.warn(f"{hits_path} differs from the scan behind the published splits", stacklevel=2)
    record = {"matrix": name, "threshold": thr, "census": census}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return hits_path, record


# ------------------------------------------------------------------------------------------------ preparation
def build(out: Path, loops_path: Path, peaks_path: Path, kr_folder: Path, hits_path: Path) -> dict:
    """Write the three splits and features.txt into `out`; returns the per-split and per-chromosome counts."""
    peaks = read_peaks(peaks_path)
    loops = read_loops(loops_path)
    # mapping first, on every usable summit, before the KR and distance restrictions
    mapped = map_calls(loops, {c: [s for s, _ in v] for c, v in peaks.items()}, *DISTANCE)
    sites = candidate_sites(peaks, kr_mask(kr_folder))
    hits = read_motif_hits(hits_path)
    signal: dict[tuple[str, int], float] = {}
    for c, v in peaks.items():                        # one value per summit position; the stronger peak wins
        for s, sig in v:
            signal[(c, s)] = max(sig, signal.get((c, s), sig))

    per_chrom, by_split = {}, {s: {"X": [], "y": [], "chrom": [], "left": [], "right": [], "weight": []}
                              for s in SPLITS}
    strata = {s: {k: Counter() for k in ("negatives_total", "negatives_kept", "called", "unknown")}
              for s in SPLITS}
    for c in AUTOSOMES:
        split = split_of(c)
        left, right = candidate_pairs(sites[c])
        n = len(left)
        rows = {"candidates": int(n), "summits": int(len(sites[c])), "split": split,
                "called": 0, "not_called": 0, "unknown": 0, "stored": 0}
        X = np.zeros((n, len(FEATURES)), dtype=np.float64)
        y = np.full(n, -1, dtype=np.int64)
        weight = np.zeros(n, dtype=np.float64)
        distance = (right - left).astype(np.float64)
        stratum = stratum_of(distance)
        X[:, 0] = np.log10(distance)
        for side, summits in (("left", left), ("right", right)):
            k = 1 if side == "left" else 2
            sig = np.array([signal[(c, int(s))] for s in summits])
            X[:, k] = np.log1p(sig)
            h = [hits[(c, int(s))] for s in summits]
            X[:, 4 if side == "left" else 5] = [x["bits"] if x["has"] else 0.0 for x in h]
            X[:, 7 if side == "left" else 8] = [0 if not x["has"] else (1 if x["strand"] == "+" else -1)
                                                for x in h]
            X[:, 10 if side == "left" else 11] = [0 if x["has"] else 1 for x in h]
            X[:, 12 if side == "left" else 13] = [x["tied"] for x in h]
        X[:, 3] = np.minimum(X[:, 1], X[:, 2])
        X[:, 6] = np.minimum(X[:, 4], X[:, 5])
        X[:, 9] = ((X[:, 7] == 1) & (X[:, 8] == -1)).astype(np.float64)
        keep = np.zeros(n, dtype=bool)
        for i in range(n):
            label = label_of((c, int(left[i]), int(right[i])), mapped)
            k = int(stratum[i])
            if label is None:
                rows["unknown"] += 1
                strata[split]["unknown"][k] += 1
                stored, w = False, 0.0
            else:
                y[i] = label
                rows["called" if label == 1 else "not_called"] += 1
                stored = split != "train" or label == 1 or keep_negative(f"{c}:{left[i]}-{right[i]}")
                w = 1.0 if (split != "train" or label == 1) else float(NEGATIVE_KEEP)
                if label == 1:
                    strata[split]["called"][k] += 1
                else:
                    strata[split]["negatives_total"][k] += 1
                    if stored:
                        strata[split]["negatives_kept"][k] += 1
                    else:
                        w = 0.0
            keep[i] = stored
            if stored:
                rows["stored"] += 1
                weight[i] = w
        d = by_split[split]
        d["X"].append(X[keep])
        d["y"].append(y[keep])
        d["chrom"].append(np.full(int(keep.sum()), f"chr{c}"))
        d["left"].append(left[keep])
        d["right"].append(right[keep])
        d["weight"].append(weight[keep])
        per_chrom[f"chr{c}"] = rows

    out.mkdir(parents=True, exist_ok=True)
    split_meta = {}
    for s in SPLITS:
        d = by_split[s]
        X = np.concatenate(d["X"]).astype(np.float32)
        y = np.concatenate(d["y"]).astype(np.int64)
        chrom = np.concatenate(d["chrom"])
        left = np.concatenate(d["left"]).astype(np.int64)
        right = np.concatenate(d["right"]).astype(np.int64)
        weight = np.concatenate(d["weight"]).astype(np.float64)
        if not np.isfinite(X).all():
            raise ValueError(f"{s}: a feature is not finite")
        if set(np.unique(y).tolist()) - {0, 1}:
            raise ValueError(f"{s}: the stored labels must be 0 or 1; unknown pairs are not stored")
        if len(set(zip(chrom.tolist(), left.tolist(), right.tolist()))) != len(y):
            raise ValueError(f"{s}: a pair is stored twice")
        np.savez_compressed(out / f"{s}.npz", X=X, y=y, group=chrom, left=left, right=right,
                            sample_weight=weight)
        universe = {k: sum(per_chrom[c][k] for c in per_chrom if per_chrom[c]["split"] == s)
                    for k in ("candidates", "called", "not_called", "unknown", "summits")}
        split_meta[s] = {
            "n": int(len(y)), "positive": int(y.sum()), "negative": int((y == 0).sum()),
            "chromosomes": sorted({c.removeprefix("chr") for c in per_chrom if per_chrom[c]["split"] == s},
                                  key=AUTOSOMES.index),
            "units": int(len(set(chrom.tolist()))),
            "universe_candidates": universe["candidates"], "universe_called": universe["called"],
            "universe_not_called": universe["not_called"], "universe_unknown_excluded": universe["unknown"],
            "universe_prevalence": universe["called"] / max(1, universe["called"] + universe["not_called"]),
            "independent_summits": universe["summits"],
            "stored_is_complete_universe": int(len(y)) == universe["called"] + universe["not_called"],
            "negative_sampling_weight": float(np.unique(weight).max()) if len(weight) else 0.0}
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    per_stratum = {s: {str(i): [strata[s]["negatives_kept"][i], strata[s]["negatives_total"][i],
                                strata[s]["called"][i], strata[s]["unknown"][i]]
                       for i in range(len(STRATA) - 1)} for s in SPLITS}
    return {"split": split_meta, "per_chromosome": per_chrom, "per_stratum": per_stratum,
            "call_mapping": mapped["census"]}


def prepare_ctcf_loop_pairing(out: Path) -> dict:
    loops_path = fetch(LOOPS[1], _raw(LOOPS[0]), LOOPS[2])
    peaks_path = fetch(PEAKS[1], _raw(PEAKS[0]), PEAKS[2])
    matrix_path = fetch(MATRIX[1], _raw(MATRIX[0]), MATRIX[2])
    kr_folder = kr_vectors()
    hits_path, scan = motif_scan(peaks_path, matrix_path)
    built = build(out, loops_path, peaks_path, kr_folder, hits_path)

    train_X = np.load(out / "train.npz")["X"].astype(np.float64)
    percentiles = {f: [float(np.percentile(train_X[:, j], p)) for p in (1, 50, 99)]
                   for j, f in enumerate(FEATURES)}
    per_chrom = built["per_chromosome"]
    return {
        "task": "ctcf_loop_pairing", "pid": "3DG-01", "domain": "3DG",
        "what": "independently occupied CTCF site pair -> is it a call of the published GM12878 HiCCUPS loop "
                "callset (1) or not called in it (0); AUPRC at natural prevalence; one item is one pair",
        "label": {
            "rule": "1 if exactly one published call maps to the pair with one independent summit in each anchor "
                    "interval; 0 if no published call maps to it",
            "classes": CLASSES,
            "zero_means": "not called in the source callset at this mapping: not demonstrated physical "
                          "non-contact and not a measured absence of a loop",
            "unknown": "a call whose anchor interval holds more than one independent summit makes every pair it "
                       "could represent ambiguous; those pairs are excluded from the binary target",
            "coverage_loss": "a call with no independent summit in one of its intervals creates no pair at all",
            "ascertainment": "the callset's own detection power, resolution and caller exclusions are not "
                             "reconstructed; the claim is conditional on this assay and this callset"},
        "features": FEATURES, "n_features": len(FEATURES),
        "feature_definition": "fixed closed-form functions of the ENCODE peak signalValue, the summit distance "
                              "and an independent JASPAR MA0139.1 scan of the hg19 peak sequence; nothing is "
                              "fitted on any split",
        "feature_train_p01_p50_p99": percentiles,
        "never_inputs": NEVER_INPUTS,
        "split": built["split"], "split_rule": SPLIT_RULE, "unit": "chromosome",
        "candidate_universe": {
            "pairs": sum(v["candidates"] for v in per_chrom.values()),
            "called": sum(v["called"] for v in per_chrom.values()),
            "not_called": sum(v["not_called"] for v in per_chrom.values()),
            "unknown_excluded": sum(v["unknown"] for v in per_chrom.values()),
            "distance_bp": list(DISTANCE), "kr": f"{MAPQ} {KR_BIN // 1000} kb KR finite and positive",
            "independent_summits": sum(v["summits"] for v in per_chrom.values()),
            "published_calls": built["call_mapping"]},
        "train_subsample": {
            "rule": f"every called training pair and 1 in {NEGATIVE_KEEP} not-called training pairs, kept when "
                    f"blake2b(pair id, key=SAMPLE_KEY, digest_size=8) mod {NEGATIVE_KEEP} == 0 "
                    "(biowsp/data/hic.py)",
            "applies_to": "train only; dev and test keep every eligible candidate at natural prevalence",
            "weight": NEGATIVE_KEEP, "strata_edges_bp": list(STRATA),
            "not_called_kept_of_total_per_stratum": {k: v[:2] for k, v in built["per_stratum"]["train"].items()},
            "why": "keeps fitting on the training chromosomes feasible; under this case-control sampling a "
                   "logistic model's slopes are unchanged and only its intercept shifts, and AUPRC depends on "
                   "the ranking alone"},
        "motif_scan": {
            "matrix": "JASPAR MA0139.1 (CTCF)", "scanner": "biowsp/data/hic.py",
            "threshold_bits": scan["threshold"]["threshold_bits"],
            "threshold_rule": "exact log-odds, uniform background, FIMO's 0.1 total pseudocount, p <= 1e-4 per "
                              "position and strand from an exact dynamic-programming null over the matrix "
                              "columns",
            "census": scan["census"],
            "source_call_motif_fields_used": False},
        "source": {
            "loops": {"file": LOOPS[0], "url": LOOPS[1], "sha256": sha256_file(loops_path)},
            "peaks": {"file": PEAKS[0], "url": PEAKS[1], "sha256": sha256_file(peaks_path)},
            "kr_normalization": {"url": KR_ARCHIVE[1], "sha256": KR_ARCHIVE[2],
                                 "members": "GM12878_combined/5kb_resolution_intrachromosomal/chrN/MAPQGE30/"
                                            "chrN_5kb.KRnorm, N = 1 ... 22"},
            "hg19": {"url": HG19[1], "sha256": HG19[2]},
            "motif_matrix": {"url": MATRIX[1], "sha256": sha256_file(matrix_path)},
            "motif_hits_sha256": sha256_file(hits_path)}}


PREPARE = {"3DG-01": prepare_ctcf_loop_pairing, "3DG-03": prepare_enhancer_promoter_contact}
