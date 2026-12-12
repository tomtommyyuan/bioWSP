"""Promoter-enhancer contacts in human monocytes (3DG-03), from promoter-capture Hi-C.

  3DG-03 enhancer_promoter_contact   one directional pair <promoter bait fragment> -> <other-end fragment> of the
                                     human HindIII promoter-capture design -> a detected CHiCAGO contact (1) or not
                                     detected in this assay (0)

Sources, all public:
  - the monocyte ("Mon") CHiCAGO object of Javierre et al. 2016 (Cell 167:1369; three merged replicates) and the
    capture design (restriction map, baitmap, proximal-pair list), OSF project u8tzp, CC BY 4.0;
  - the H3K4me1 and H3K27ac MACS2 peaks of the BLUEPRINT CD14+/CD16- classical monocyte sample C000S5H2 (GRCh37);
  - the Ensembl GRCh37.75 GTF.

Items: design pairs on one autosome, 20 kb to 1 Mb apart by the design's own distance, whose bait carries an
Ensembl v75 promoter name and whose other end is not a bait and is a putative active enhancer: it overlaps a common
interval of the merged H3K4me1 and H3K27ac peak covers and no +/-2 kb window around any Ensembl v75 transcript TSS.
Label: the stored CHiCAGO score, >= 5 is 1 and < 5 is 0, among pairs with a stored row, N > 0 and a finite score. A
design pair absent from the object has no read at all; it is unknown and left out, never a negative.
Inputs (12): log10 of the design distance; at the other end the share of the fragment covered by the common
interval and by each mark and log1p of the largest peak signalValue of each mark; at the bait the share covered and
the signal of each mark and a 0/1 mask per mark (a promoter without a peak of a mark gets the training mean as its
signal). The ten continuous inputs are standardized with the training mean and population sd; fragment length is
not an input. Coordinates: the restriction map is 1-based inclusive and becomes BED [start - 1, end); a transcript's
TSS base is start - 1 on + and end - 1 on -; the peak files are BED already.
Split: whole autosomes, shared with 3DG-01: dev chr3/8/16/21, test chr2/6/12/18/22, train the other thirteen.

Steps (`prepare_enhancer_promoter_contact`):
  1. download the sources; the object is published in two parts and is the gunzip of their concatenation
  2. scripts/hic_pchic_design_window.R: every design-window pair, left-joined to the stored object. Needs R with the
     Bioconductor package Chicago and data.table (the published splits were made with R 4.6.1, Chicago 1.40.0 and
     data.table 1.18.6.1); reading the 7.1 GB object takes about 75 GB of memory
  3. the enhancer annotation, the pair join, the inputs and the split (here; about 1.5 GB of memory)
"""
from __future__ import annotations

import gzip
import shutil
import subprocess
import tarfile
import warnings
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file

SOURCE = "hic"                           # folder under $BIOWSP_RAW, shared with 3DG-01 (this task: hic/pchic/)

CLASSES = ["not_detected", "detected"]
SPLITS = ("train", "dev", "test")
AUTOSOMES = tuple(str(i) for i in range(1, 23))
SCORE_CUTOFF = 5.0                       # the published CHiCAGO convention
PROMOTER_FLANK_BP = 2000                 # +/- this many bases around every Ensembl v75 transcript TSS
MIN_DISTANCE, MAX_DISTANCE = 20_000, 1_000_000       # the design window, inclusive at both ends
SIGNAL_COLUMN = 6                        # MACS2 BED `signalValue`, the measured fold enrichment
TRAIN_CHROMS = ("1", "4", "5", "7", "9", "10", "11", "13", "14", "15", "17", "19", "20")
DEV_CHROMS = ("3", "8", "16", "21")
TEST_CHROMS = ("2", "6", "12", "18", "22")
FEATURES = ("log10_distance",
            "other_end_enhancer_fraction", "other_end_h3k4me1_fraction", "other_end_h3k27ac_fraction",
            "other_end_h3k4me1_signal", "other_end_h3k27ac_signal",
            "bait_h3k4me1_fraction", "bait_h3k27ac_fraction",
            "bait_h3k4me1_signal", "bait_h3k27ac_signal",
            "bait_h3k4me1_present", "bait_h3k27ac_present")
MASKS = ("bait_h3k4me1_present", "bait_h3k27ac_present")
DISTANCE_BINS = (("20-50kb", 20_000, 50_000), ("50-100kb", 50_000, 100_000),
                 ("100-200kb", 100_000, 200_000), ("200-500kb", 200_000, 500_000),
                 ("500-1000kb", 500_000, 1_000_001))
PAIR_COLUMNS = ("baitID", "otherEndID", "distance", "chromosome", "observed_in_object", "N", "score",
                "label", "status")

# ------------------------------------------------------------------------------------------------- sources
OSF = "https://osf.io/download/"
BLUEPRINT = ("https://ftp.ebi.ac.uk/pub/databases/blueprint/data/homo_sapiens/GRCh37/Venous_blood/C000S5/"
             "CD14-positive_CD16-negative_classical_monocyte/ChIP-Seq/NCMLS/")
DOWNLOADS = {  # name: (url, file, bytes, sha256)
    "rds_part0": (OSF + "qcxfc/", "Mon_merged.rds.gz00", 4_294_967_296,
                  "42e81a37c4631eeb594c1a774e931a93de88cd238cbfdf9021188220841bf356"),
    "rds_part1": (OSF + "ycpqp/", "Mon_merged.rds.gz01", 2_702_157_657,
                  "3428751396f2217194b757d0933c39b3c39f90c267d9bc15cc1b13e17ab30dca"),
    "design": (OSF + "e594p/", "human_PCHiC_hg19_HindIII_design.tar.gz", 117_056_270,
               "584f73d01f123b20b976aa242c868e2099415a5b3d388aa6f326c7c4b5231ca0"),
    "h3k4me1": (BLUEPRINT + "C000S5H2.H3K4me1.ppqt_macs2_broad_v2.20141014.bed.gz",
                "C000S5H2.H3K4me1.ppqt_macs2_broad_v2.20141014.bed.gz", 2_468_591,
                "388439ef5d2c147d2b7816fc559b289ebd79cb6d780718cba8d9ddc651e48211"),
    "h3k27ac": (BLUEPRINT + "C000S5H2.H3K27ac.ppqt_macs2_v2.20130415.bed.gz",
                "C000S5H2.H3K27ac.ppqt_macs2_v2.20130415.bed.gz", 650_638,
                "4acf74aab5f0c393aafc3eb2d7593a708267dd2621fb009701d4568d1002c690"),
    "gtf": ("https://ftp.ensembl.org/pub/release-75/gtf/homo_sapiens/Homo_sapiens.GRCh37.75.gtf.gz",
            "Homo_sapiens.GRCh37.75.gtf.gz", 39_344_043,
            "770f48d9aecd9bdecdf147fd141c23670b215bccbdbfa459048f45b02581c2ed"),
}
RDS = ("Mon_merged.rds", 7_107_021_221, "2fb838715940548fc94b059a84b340162fdce2126a189b762cda587fec5c9d12")
DESIGN_FILES = {  # name: (file in the design archive, bytes, sha256)
    "rmap": ("Digest_Human_HindIII.rmap", 23_249_035,
             "5f852836fbd0af9b4f8991402600bbb3e69eb60a655c283ca435df195c27ac77"),
    "baitmap": ("Digest_Human_HindIII_baits_e75_ID.baitmap", 866_386,
                "1b3eb51908e49f71349c48d122ea5d5f1d5c78a13ef2b2f4510c6f40a57e18c5"),
    "poe": ("Human_HindIII_proxOE.poe", None, None),
}
# The design-window export behind the published splits (9,700,066 rows). An export made with other versions of
# R / data.table can differ in its compressed bytes; the splits it gives are what `biowsp verify` checks.
PAIRS = ("Mon_design_window", 301_442_133, "bcabed16ea5822266228319d789490d154cb81743d9f18381bcc6ed094021e3e")
# Facts of the whole stored object and of the design's proximal-pair list (from the R export's audit).
STORED_ROWS, PROXOE_PAIRS = 270_680_713, 15_933_991


def _raw(*parts) -> Path:
    return raw(SOURCE, "pchic", *parts)


def _check(path: Path, sha256: str) -> Path:
    if sha256_file(path) != sha256:
        raise ValueError(f"{path}: sha256 differs from the published file ({sha256[:12]}...)")
    return path


def _concatenated(parts):
    """The bytes of several files read as one stream."""
    class Stream:
        def __init__(self):
            self.files, self.f = [open(p, "rb") for p in parts], 0

        def read(self, n=-1):
            out = b""
            while self.f < len(self.files) and (n < 0 or len(out) < n):
                chunk = self.files[self.f].read(-1 if n < 0 else n - len(out))
                if not chunk:
                    self.files[self.f].close()
                    self.f += 1
                out += chunk
            return out

    return Stream()


def _get(key: str) -> Path:
    url, name, _, sha = DOWNLOADS[key]
    return fetch(url, _raw(name), sha)


def contact_object() -> Path:
    """Mon_merged.rds: its two OSF parts are one gzip file split at 4 GiB."""
    rds = _raw(RDS[0])
    if not rds.exists():
        parts = [_get("rds_part0"), _get("rds_part1")]
        tmp = rds.with_name(rds.name + ".part")
        with open(tmp, "wb") as out, gzip.GzipFile(fileobj=_concatenated(parts)) as z:
            shutil.copyfileobj(z, out, 1 << 24)
        tmp.rename(rds)
    return _check(rds, RDS[2])


def design_files() -> dict[str, Path]:
    """The restriction map, baitmap and proximal-pair list, taken out of the capture design archive."""
    design = _raw("design")
    if not all((design / name).exists() for name, _, _ in DESIGN_FILES.values()):
        archive = _get("design")
        with tarfile.open(archive) as tar:
            members = {}
            for m in tar.getmembers():
                if m.isfile() and Path(m.name).name in {f for f, _, _ in DESIGN_FILES.values()}:
                    if Path(m.name).name in members:
                        raise ValueError(f"{archive}: {Path(m.name).name} appears twice")
                    members[Path(m.name).name] = m
            for name, _, _ in DESIGN_FILES.values():
                dest = design / name
                if dest.exists():
                    continue
                if name not in members:
                    raise ValueError(f"{archive}: no {name}")
                design.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                with tar.extractfile(members[name]) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                tmp.rename(dest)
    return {key: _check(design / name, sha) if sha else design / name
            for key, (name, _, sha) in DESIGN_FILES.items()}


def sources() -> dict[str, Path]:
    """Download (once) and unpack every source, run the R export once; return the paths the build reads."""
    paths = design_files() | {k: _get(k) for k in ("h3k4me1", "h3k27ac", "gtf")}
    prefix = _raw("derived", PAIRS[0])
    final = prefix.with_name(prefix.name + ".pairs.tsv.gz")
    paths["pairs"] = final if final.exists() else design_window(contact_object(), _raw("design"), prefix)
    return paths


def design_window(rds: Path, design: Path, prefix: Path) -> Path:
    """Run scripts/hic_pchic_design_window.R once; return its completed `<prefix>.pairs.tsv.gz`."""
    final = prefix.with_name(prefix.name + ".pairs.tsv.gz")
    if final.exists():
        return final
    left = sorted(prefix.parent.glob(prefix.name + ".*")) if prefix.parent.exists() else []
    if left:
        raise RuntimeError(f"an earlier, incomplete export left {[p.name for p in left]} in {prefix.parent}; "
                           "remove them and run again")
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("3DG-03 needs Rscript with the R packages Chicago (Bioconductor) and data.table to read "
                           f"the CHiCAGO object {rds} (the published splits were made with R 4.6.1, Chicago 1.40.0 "
                           "and data.table 1.18.6.1; about 75 GB of memory)")
    script = Path(__file__).with_name("scripts") / "hic_pchic_design_window.R"
    subprocess.run([rscript, str(script), str(rds), str(design), str(prefix)], check=True)
    if not final.exists():
        raise RuntimeError(f"{script.name} finished without writing {final}")
    return final


# ------------------------------------------------------------------------------------------ small helpers
def open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def strip_chr(name: str) -> str:
    """The peak files carry a `chr` prefix; the restriction map and the Ensembl GTF do not."""
    return name[3:] if name.startswith("chr") else name


def tss_base(start: int, end: int, strand: str) -> int:
    """The BED (0-based) base of a transcript's TSS, from its 1-based inclusive GTF coordinates."""
    if strand == "+":
        return start - 1
    if strand == "-":
        return end - 1
    raise ValueError(f"a transcript needs a + or - strand, got {strand!r}")


def promoter_window(tss: int, flank: int = PROMOTER_FLANK_BP) -> tuple[int, int]:
    """The `+/- flank` window around a TSS base, BED half-open, clamped at the sequence start: the TSS base and
    `flank` bases on either side (2 * flank + 1 bases)."""
    return max(0, tss - flank), tss + flank + 1


def merge_intervals(intervals) -> list[list[int]]:
    """Sorted half-open intervals merged where they overlap or touch."""
    out: list[list[int]] = []
    for s, e in sorted((int(s), int(e)) for s, e in intervals):
        if e < s:
            raise ValueError(f"not a half-open interval: [{s}, {e})")
        if e == s:
            continue                                        # an empty interval covers nothing
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def intersect_covers(a, b) -> list[list[int]]:
    """The common genomic intervals of two merged covers: every stretch of sequence inside both."""
    a, b = merge_intervals(a), merge_intervals(b)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


class Cover:
    """Disjoint, sorted half-open intervals on one sequence, with vectorised covered-bases and overlap queries.
    A touching interval (`end == next start`) does not overlap; a single shared base does."""

    def __init__(self, intervals):
        iv = merge_intervals(intervals)
        self.start = np.array([s for s, _ in iv], dtype=np.int64)
        self.end = np.array([e for _, e in iv], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.end - self.start)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self.start.size)

    @property
    def bp(self) -> int:
        return int(self.cum[-1]) if len(self) else 0

    def _prefix(self, x: np.ndarray) -> np.ndarray:
        """Covered bases in `[0, x)`, for each x."""
        k = np.searchsorted(self.start, x, side="right") - 1
        inside = np.clip(x - self.start[np.maximum(k, 0)],
                         0, (self.end - self.start)[np.maximum(k, 0)])
        return np.where(k >= 0, self.cum[np.maximum(k, 0)] + inside, 0)

    def covered_bp(self, starts, ends) -> np.ndarray:
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        if not len(self):
            return np.zeros(starts.shape, dtype=np.int64)
        return (self._prefix(ends) - self._prefix(starts)).astype(np.int64)


class PeakSet(Cover):
    """One mark's peaks: the merged cover, and each peak's measured `signalValue` for the per-fragment maximum."""

    def __init__(self, starts, ends, signal):
        order = np.argsort(np.asarray(starts, dtype=np.int64), kind="stable")
        s = np.asarray(starts, dtype=np.int64)[order]
        e = np.asarray(ends, dtype=np.int64)[order]
        super().__init__(list(zip(s.tolist(), e.tolist())))
        self.peak_start, self.peak_end = s, e
        self.signal = np.asarray(signal, dtype=np.float64)[order]

    def max_signal(self, starts, ends) -> np.ndarray:
        """The largest measured `signalValue` among the peaks overlapping each interval; NaN where none does."""
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        out = np.full(starts.shape, np.nan, dtype=np.float64)
        if not self.peak_start.size:
            return out
        lo = np.searchsorted(self.peak_end, starts, side="right")
        hi = np.searchsorted(self.peak_start, ends, side="left")
        for i in np.nonzero(hi > lo)[0]:
            out[i] = self.signal[lo[i]:hi[i]].max()
        return out

    def peak_count(self, starts, ends) -> np.ndarray:
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        if not self.peak_start.size:
            return np.zeros(starts.shape, dtype=np.int64)
        return (np.searchsorted(self.peak_start, ends, side="left")
                - np.searchsorted(self.peak_end, starts, side="right")).astype(np.int64)


def distance_bin(distance) -> np.ndarray:
    """The five distance strata; every design-window pair falls in exactly one."""
    d = np.asarray(distance, dtype=np.int64)
    out = np.full(d.shape, "", dtype="<U12")
    for name, lo, hi in DISTANCE_BINS:
        out[(d >= lo) & (d < hi)] = name
    if (out == "").any():
        raise ValueError("a design pair falls outside the 20 kb - 1 Mb strata")
    return out


def score_status(observed, n, score):
    """The label of every design pair, from the stored object's own columns (as the R export computes it):
    eligible only with a stored row, N > 0 and a finite score; score >= 5 is 1 and < 5 is 0; anything else is
    unknown, returned as -1 and never written into `y`."""
    observed = np.asarray(observed, dtype=bool)
    n = np.asarray(n, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if not (observed.shape == n.shape == score.shape):
        raise ValueError("length mismatch")
    eligible = observed & np.isfinite(n) & (n > 0) & np.isfinite(score)
    if np.any(eligible & (score < 0)):
        raise ValueError("negative CHiCAGO score")
    label = np.where(eligible, (score >= SCORE_CUTOFF).astype(np.int64), -1)
    status = np.where(~observed, "absent_unknown",
                      np.where(~eligible, "observed_unusable_unknown", "observed_finite_score")).astype("<U26")
    return eligible, label, status


def split_of_chromosome() -> dict[str, str]:
    m = ({c: "train" for c in TRAIN_CHROMS} | {c: "dev" for c in DEV_CHROMS}
         | {c: "test" for c in TEST_CHROMS})
    if sorted(m) != sorted(AUTOSOMES):
        raise ValueError("the split map does not cover the twenty-two autosomes exactly once")
    return m


def fit_train_transform(raw: np.ndarray, train_mask: np.ndarray):
    """Impute and standardise, fitted on the training rows only.

    A missing promoter mark is filled with the training mean of that input (its 0/1 mask says it is missing); the
    ten continuous inputs are then centred and scaled by the training mean and population sd. Masks are not scaled.
    """
    raw = np.asarray(raw, dtype=np.float64)
    train_mask = np.asarray(train_mask, dtype=bool)
    if raw.shape[1] != len(FEATURES):
        raise ValueError(f"expected {len(FEATURES)} inputs, got {raw.shape[1]}")
    if not train_mask.any():
        raise ValueError("no training row to fit the transform on")
    out = raw.copy()
    imputation, scaling, missing = {}, {}, {}
    for j, f in enumerate(FEATURES):
        col = out[:, j]
        absent = ~np.isfinite(col)
        missing[f] = int(absent.sum())
        if absent.any():
            if f in MASKS:
                raise ValueError(f"{f}: a mask can never be missing")
            present = col[train_mask & ~absent]
            if not present.size:
                raise ValueError(f"{f}: no training value to impute from")
            imputation[f] = float(present.mean())
            col[absent] = imputation[f]
        if f in MASKS:
            if set(np.unique(col).tolist()) - {0.0, 1.0}:
                raise ValueError(f"{f}: a mask must be 0 or 1")
            continue
        mean = float(col[train_mask].mean())
        sd = float(col[train_mask].std(ddof=0))
        if not np.isfinite(sd) or sd == 0.0:
            raise ValueError(f"{f}: the training rows have no spread, so it cannot be standardised")
        scaling[f] = {"mean": mean, "sd": sd}
        out[:, j] = (col - mean) / sd
    if not np.isfinite(out).all():
        raise ValueError("a scaled input is not finite")
    return out, imputation, scaling, missing


def percentiles(values: np.ndarray, rows: np.ndarray) -> dict:
    return {f: [float(v) for v in np.percentile(values[rows, j], [1, 50, 99])] for j, f in enumerate(FEATURES)}


def _imputed(raw: np.ndarray, imputation: dict) -> np.ndarray:
    """`raw` with the training-mean fill applied (what the raw percentiles are taken over)."""
    out = np.asarray(raw, dtype=np.float64).copy()
    for f, fill in imputation.items():
        j = FEATURES.index(f)
        out[~np.isfinite(out[:, j]), j] = fill
    return out


# ------------------------------------------------------------------------------- the design and the marks
def read_rmap(path: Path) -> dict:
    """The restriction map. It must tile each chromosome from 1 with end + 1 == next start (1-based inclusive);
    the BED form is [start - 1, end)."""
    chrom, start, end, fid = [], [], [], []
    with open_text(path) as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 4:
                raise ValueError(f"{path}:{ln}: expected 4 rmap columns, got {len(f)}")
            chrom.append(strip_chr(f[0]))
            start.append(int(f[1]))
            end.append(int(f[2]))
            fid.append(int(f[3]))
    chrom = np.array(chrom, dtype="<U4")
    start, end, fid = (np.array(v, dtype=np.int64) for v in (start, end, fid))
    if np.unique(fid).size != fid.size:
        raise ValueError("duplicate design fragment ids in the restriction map")
    same = chrom[1:] == chrom[:-1]
    bad = int(np.sum(same & ~(end[:-1] + 1 == start[1:])))
    if bad or int(start[0]) != 1:
        raise ValueError(f"the restriction map does not tile 1-based inclusively: first start {int(start[0])}, "
                         f"{bad} non-contiguous same-chromosome transitions")
    bed_start, bed_end = start - 1, end
    return {"chrom": chrom, "start": start, "end": end, "fragmentID": fid,
            "bed_start": bed_start, "bed_end": bed_end, "length": bed_end - bed_start}


def read_baitmap(path: Path, rmap: dict) -> dict:
    """The captured promoter fragments and their Ensembl v75 promoter names."""
    fid, annotation = [], []
    with open_text(path) as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) not in (4, 5):
                raise ValueError(f"{path}:{ln}: expected 4 or 5 baitmap columns, got {len(f)}")
            fid.append(int(f[3]))
            name = f[4].strip() if len(f) == 5 else ""
            annotation.append("" if name in ("", ".", "NA") else name)
    fid = np.array(fid, dtype=np.int64)
    if np.unique(fid).size != fid.size:
        raise ValueError("duplicate bait fragment ids")
    known = set(rmap["fragmentID"].tolist())
    if [b for b in fid.tolist() if b not in known]:
        raise ValueError("a bait is outside the restriction map")
    return {"fragmentID": fid, "has_promoter": np.array([bool(a) for a in annotation], dtype=bool)}


def read_peaks(path: Path) -> tuple[dict[str, PeakSet], dict]:
    """One MACS2 BED file: already 0-based half-open, `chr` prefix stripped, autosomes kept."""
    per: dict[str, list] = {}
    total = autosomal = 0
    with open_text(path) as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) <= SIGNAL_COLUMN:
                raise ValueError(f"{path}:{ln}: a MACS2 peak needs a signalValue column")
            start, end = int(f[1]), int(f[2])
            total += 1
            if end <= start:
                continue
            c = strip_chr(f[0])
            if c not in AUTOSOMES:
                continue
            autosomal += 1
            per.setdefault(c, []).append((start, end, float(f[SIGNAL_COLUMN])))
    peaks = {c: PeakSet([s for s, _, _ in v], [e for _, e, _ in v], [g for _, _, g in v])
             for c, v in per.items()}
    return peaks, {"peaks_total": total, "peaks_autosomal": autosomal}


def read_transcript_tss(path: Path) -> tuple[dict[str, list[int]], dict]:
    """The TSS base of every autosomal Ensembl transcript (transcripts, not genes)."""
    per: dict[str, list[int]] = {}
    total = autosomal = 0
    with open_text(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if len(f) < 8 or f[2] != "transcript":
                continue
            total += 1
            c = strip_chr(f[0])
            if c not in AUTOSOMES:
                continue
            autosomal += 1
            per.setdefault(c, []).append(tss_base(int(f[3]), int(f[4]), f[6]))
    return per, {"transcripts_total": total, "transcripts_autosomal": autosomal}


def enhancer_universe(k4: dict, k27: dict, tss: dict) -> tuple[dict, dict, dict]:
    """Per chromosome: the common intervals of the two merged marks, and the merged promoter windows."""
    common, promoter = {}, {}
    totals = dict.fromkeys(("h3k4me1_bp", "h3k27ac_bp", "common_intervals", "common_bp", "promoter_bp"), 0)
    for c in AUTOSOMES:
        a, b = k4.get(c), k27.get(c)
        common[c] = Cover(intersect_covers(list(zip(a.start.tolist(), a.end.tolist())) if a else [],
                                           list(zip(b.start.tolist(), b.end.tolist())) if b else []))
        promoter[c] = Cover([promoter_window(t) for t in tss.get(c, [])])
        totals["h3k4me1_bp"] += a.bp if a else 0
        totals["h3k27ac_bp"] += b.bp if b else 0
        totals["common_intervals"] += len(common[c])
        totals["common_bp"] += common[c].bp
        totals["promoter_bp"] += promoter[c].bp
    return common, promoter, totals


def annotate_fragments(rmap: dict, k4: dict, k27: dict, common: dict, promoter: dict) -> dict:
    """Every autosomal restriction fragment's mark overlaps, peak signals and enhancer eligibility."""
    n = rmap["fragmentID"].size
    cols = {k: np.zeros(n, dtype=np.int64) for k in ("common_bp", "k4_bp", "k27_bp", "prom_bp", "k4_n", "k27_n")}
    cols["k4_sig"] = np.full(n, np.nan)
    cols["k27_sig"] = np.full(n, np.nan)
    autosomal = np.isin(rmap["chrom"], list(AUTOSOMES))
    for c in AUTOSOMES:
        rows = np.nonzero(rmap["chrom"] == c)[0]
        if not rows.size:
            continue
        s, e = rmap["bed_start"][rows], rmap["bed_end"][rows]
        a, b = k4.get(c), k27.get(c)
        cols["common_bp"][rows] = common[c].covered_bp(s, e)
        cols["prom_bp"][rows] = promoter[c].covered_bp(s, e)
        if a is not None:
            cols["k4_bp"][rows] = a.covered_bp(s, e)
            cols["k4_n"][rows] = a.peak_count(s, e)
            cols["k4_sig"][rows] = a.max_signal(s, e)
        if b is not None:
            cols["k27_bp"][rows] = b.covered_bp(s, e)
            cols["k27_n"][rows] = b.peak_count(s, e)
            cols["k27_sig"][rows] = b.max_signal(s, e)
    eligible = autosomal & (cols["common_bp"] > 0) & (cols["prom_bp"] == 0)
    census = {
        "autosomal_fragments": int(autosomal.sum()),
        "fragments_overlapping_common_interval": int((autosomal & (cols["common_bp"] > 0)).sum()),
        "of_those_overlapping_a_tss_window":
            int((autosomal & (cols["common_bp"] > 0) & (cols["prom_bp"] > 0)).sum()),
        "putative_active_enhancer_fragments": int(eligible.sum()),
    }
    return {"eligible": eligible, "census": census, **cols}


# ------------------------------------------------------------------------------- the design-window pairs
def stream_design_window(pairs: Path, rmap: dict, bait: dict, frag: dict, chunk_rows: int = 1_000_000) -> dict:
    """Read the design-window export in chunks, check it, count it, and keep the pairs whose other end is an
    eligible enhancer. The export's own `label` / `status` columns must agree with `score_status`."""
    import pandas as pd

    max_fid = int(rmap["fragmentID"].max())
    chrom_of = np.full(max_fid + 1, "", dtype="<U4")
    chrom_of[rmap["fragmentID"]] = rmap["chrom"]
    eligible_end = np.zeros(max_fid + 1, dtype=bool)
    eligible_end[rmap["fragmentID"][frag["eligible"]]] = True
    is_bait = np.zeros(max_fid + 1, dtype=bool)
    is_bait[bait["fragmentID"]] = True
    has_promoter = np.zeros(max_fid + 1, dtype=bool)
    has_promoter[bait["fragmentID"][bait["has_promoter"]]] = True

    keep: list[dict] = []
    key_dir, key_und = [], []
    rows = 0
    by_status = {"observed_finite_score": 0, "observed_unusable_unknown": 0, "absent_unknown": 0}
    disagreements = 0
    violations = {"not_autosomal_cis": 0, "outside_window": 0, "other_end_is_a_bait": 0,
                  "bait_without_promoter_name": 0}

    reader = pd.read_csv(pairs, sep="\t", usecols=list(PAIR_COLUMNS), chunksize=chunk_rows,
                         dtype={"chromosome": "string", "observed_in_object": "string", "status": "string"})
    for chunk in reader:
        b = chunk["baitID"].to_numpy(dtype=np.int64)
        o = chunk["otherEndID"].to_numpy(dtype=np.int64)
        d = chunk["distance"].to_numpy(dtype=np.int64)
        c = chunk["chromosome"].to_numpy(dtype=object).astype("<U4")
        flag = chunk["observed_in_object"].to_numpy(dtype=object)
        if set(map(str, np.unique(flag).tolist())) - {"TRUE", "FALSE"}:
            raise ValueError("observed_in_object must be TRUE or FALSE")
        observed = (flag.astype("<U5") == "TRUE")
        n = chunk["N"].to_numpy(dtype=np.float64)
        score = chunk["score"].to_numpy(dtype=np.float64)
        rows += len(b)

        same = (chrom_of[b] == chrom_of[o]) & (chrom_of[b] == c)
        violations["not_autosomal_cis"] += int(np.sum(~same | ~np.isin(c, AUTOSOMES)))
        violations["outside_window"] += int(np.sum((d < MIN_DISTANCE) | (d > MAX_DISTANCE)))
        violations["other_end_is_a_bait"] += int(np.sum(is_bait[o]))
        violations["bait_without_promoter_name"] += int(np.sum(~has_promoter[b]))

        _, label, status = score_status(observed, n, score)
        want = chunk["label"].to_numpy(dtype=np.float64)
        disagreements += int(np.sum(np.where(np.isfinite(want), want, -1).astype(np.int64) != label))
        disagreements += int(np.sum(chunk["status"].to_numpy(dtype=object).astype("<U26") != status))
        for name in by_status:
            by_status[name] += int(np.sum(status == name))
        bins = distance_bin(d)
        key_dir.append(b * (1 << 21) + o)
        key_und.append(np.minimum(b, o) * (1 << 21) + np.maximum(b, o))

        take = eligible_end[o]
        if take.any():
            keep.append({"bait": b[take], "other_end": o[take], "distance": d[take], "chromosome": c[take],
                         "label": label[take], "status": status[take], "bin": bins[take]})

    if sum(violations.values()):
        raise ValueError(f"the export is not the design window: {violations}")
    if disagreements:
        raise ValueError(f"{disagreements} rows disagree with the export's own label/status")
    key_dir = np.concatenate(key_dir) if key_dir else np.zeros(0, dtype=np.int64)
    key_und = np.concatenate(key_und) if key_und else np.zeros(0, dtype=np.int64)
    if rows != sum(by_status.values()):
        raise ValueError("the status census does not cover every design-window row")
    if np.unique(key_dir).size != rows:
        raise ValueError("a directional design pair appears twice in the export")
    if np.unique(key_und).size != rows:
        raise ValueError("a design pair appears in both directions in the export")
    fields = ("bait", "other_end", "distance", "chromosome", "label", "status", "bin")
    empty = {"chromosome": np.zeros(0, dtype="<U4"), "status": np.zeros(0, dtype="<U26"),
             "bin": np.zeros(0, dtype="<U12")}
    kept = ({k: np.concatenate([part[k] for part in keep]) for k in fields} if keep
            else {k: empty.get(k, np.zeros(0, dtype=np.int64)) for k in fields})
    return {"census": {"design_window_rows": rows, **by_status}, "kept": kept}


def enhancer_restricted_denominator(kept: dict) -> dict:
    """The design pairs left after the enhancer restriction of the other end, with every exclusion counted."""
    status, label = kept["status"], kept["label"]
    observed = status == "observed_finite_score"
    total = int(len(status))
    return {
        "enhancer_restricted_design_pairs": total,
        "observed_finite_score": int(observed.sum()),
        "label_1": int(np.sum(observed & (label == 1))), "label_0": int(np.sum(observed & (label == 0))),
        "prevalence_among_observed":
            float(np.sum(observed & (label == 1)) / observed.sum()) if observed.sum() else 0.0,
        "unknown_absent_from_object": int(np.sum(status == "absent_unknown")),
        "unknown_observed_but_no_read_or_nonfinite_fit": int(np.sum(status == "observed_unusable_unknown")),
        "unknown_share_of_the_denominator": float((total - observed.sum()) / total) if total else 0.0,
    }


# -------------------------------------------------------------------------------------------- the arrays
def build_arrays(kept: dict, rmap: dict, frag: dict) -> dict:
    """The twelve inputs, the train-only transform and the fixed whole-autosome split."""
    observed = kept["status"] == "observed_finite_score"
    item = {k: v[observed] for k, v in kept.items()}
    chrom = item["chromosome"].astype("<U2")
    order = np.argsort(chrom, kind="stable")                # whole-chromosome blocks, lexicographic, order kept
    item = {k: v[order] for k, v in item.items()}
    chrom = chrom[order]

    max_fid = int(rmap["fragmentID"].max())

    def by_id(values, fill):
        out = np.full(max_fid + 1, fill, dtype=np.float64)
        out[rmap["fragmentID"]] = values
        return out

    length = by_id(rmap["length"].astype(np.float64), np.nan)
    common = by_id(frag["common_bp"].astype(np.float64), np.nan)
    k4_bp, k27_bp = by_id(frag["k4_bp"].astype(np.float64), np.nan), by_id(frag["k27_bp"].astype(np.float64), np.nan)
    k4_sig, k27_sig = by_id(frag["k4_sig"], np.nan), by_id(frag["k27_sig"], np.nan)
    k4_n, k27_n = by_id(frag["k4_n"].astype(np.float64), 0.0), by_id(frag["k27_n"].astype(np.float64), 0.0)

    b, o = item["bait"], item["other_end"]
    raw_x = np.column_stack([
        np.log10(item["distance"].astype(np.float64)),
        common[o] / length[o], k4_bp[o] / length[o], k27_bp[o] / length[o],
        np.log1p(k4_sig[o]), np.log1p(k27_sig[o]),
        k4_bp[b] / length[b], k27_bp[b] / length[b],
        np.log1p(k4_sig[b]), np.log1p(k27_sig[b]),
        (k4_n[b] > 0).astype(np.float64), (k27_n[b] > 0).astype(np.float64),
    ])
    split_map = split_of_chromosome()
    split = np.array([split_map[c] for c in chrom.tolist()], dtype="<U5")
    X, imputation, scaling, missing = fit_train_transform(raw_x, split == "train")
    filled = _imputed(raw_x, imputation)
    y = item["label"].astype(np.int64)
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("a label is not 0 or 1; unknown items must be excluded, never filled")
    arrays = {name: {"X": X[split == name].astype(np.float32), "y": y[split == name],
                     "group": chrom[split == name], "bait": b[split == name], "other_end": o[split == name]}
              for name in SPLITS}
    return {"arrays": arrays, "missing_mark_counts": missing, "imputation_train_only": imputation,
            "scaling_train_only": scaling, "raw_train_percentiles": percentiles(filled, split == "train"),
            "scaled_train_percentiles": percentiles(X, split == "train")}


def build(paths: dict, *, pinned: bool = True, chunk_rows: int = 1_000_000) -> dict:
    """From the six inputs (rmap, baitmap, pairs, h3k4me1, h3k27ac, gtf) to the arrays and their statistics."""
    if pinned:
        want = {"rmap": DESIGN_FILES["rmap"][2], "baitmap": DESIGN_FILES["baitmap"][2],
                **{k: DOWNLOADS[k][3] for k in ("h3k4me1", "h3k27ac", "gtf")}}
        for k, sha in want.items():
            _check(paths[k], sha)
        if sha256_file(paths["pairs"]) != PAIRS[2]:
            warnings.warn(f"{paths['pairs']} is not byte-identical to the design-window export behind the "
                          "published splits (other R / data.table versions compress differently); building from it")
    rmap = read_rmap(paths["rmap"])
    bait = read_baitmap(paths["baitmap"], rmap)
    k4, k4_census = read_peaks(paths["h3k4me1"])
    k27, k27_census = read_peaks(paths["h3k27ac"])
    tss, tss_census = read_transcript_tss(paths["gtf"])
    common, promoter, totals = enhancer_universe(k4, k27, tss)
    frag = annotate_fragments(rmap, k4, k27, common, promoter)
    stream = stream_design_window(paths["pairs"], rmap, bait, frag, chunk_rows)
    built = build_arrays(stream["kept"], rmap, frag)
    fragments = frag["census"]
    built["enhancer_universe"] = {
        "h3k4me1_peaks": [k4_census["peaks_total"], k4_census["peaks_autosomal"]],
        "h3k27ac_peaks": [k27_census["peaks_total"], k27_census["peaks_autosomal"]],
        "transcripts": [tss_census["transcripts_total"], tss_census["transcripts_autosomal"]],
        "promoter_flank_bp": PROMOTER_FLANK_BP,
        "h3k4me1_bp": totals["h3k4me1_bp"], "h3k27ac_bp": totals["h3k27ac_bp"],
        "common_intervals": totals["common_intervals"], "common_bp": totals["common_bp"],
        "promoter_window_bp": totals["promoter_bp"],
        "autosomal_fragments": fragments["autosomal_fragments"],
        "fragments_overlapping_a_common_interval": fragments["fragments_overlapping_common_interval"],
        "of_those_excluded_by_a_tss_window": fragments["of_those_overlapping_a_tss_window"],
        "putative_active_enhancer_fragments": fragments["putative_active_enhancer_fragments"],
        "what_putative_means": ("two histone marks of one independent BLUEPRINT reference donor, not a "
                                "demonstrated causal enhancer and not a matched donor of the three merged "
                                "assay replicates")}
    built["design_window"] = stream["census"]
    built["denominator"] = enhancer_restricted_denominator(stream["kept"])
    return built


# ------------------------------------------------------------------------------------------- the task
def prepare_enhancer_promoter_contact(out: Path, paths: dict | None = None, pinned: bool = True) -> dict:
    """Write 3DG-03's splits, features.txt and classes.txt into `out`; return its meta.

    `paths` (the six inputs of `build`) and `pinned=False` are for building from other files, e.g. test fixtures.
    """
    paths = sources() if paths is None else paths
    built = build(paths, pinned=pinned)
    split_of = split_of_chromosome()
    split_meta, anchors = {}, {}
    for split in SPLITS:
        z = built["arrays"][split]
        X = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"], dtype=np.int64)
        g = np.asarray([str(v) for v in z["group"]])
        bait = np.asarray(z["bait"], dtype=np.int64)
        other = np.asarray(z["other_end"], dtype=np.int64)
        if X.shape != (len(y), len(FEATURES)):
            raise ValueError(f"{split}: X has shape {X.shape}, expected {(len(y), len(FEATURES))}")
        if not np.isfinite(X).all():
            raise ValueError(f"{split}: a feature is not finite")
        if set(np.unique(y).tolist()) - {0, 1}:
            raise ValueError(f"{split}: a label is not 0 or 1; unknown items must be excluded, never filled")
        if not (len(y) == len(g) == len(bait) == len(other)):
            raise ValueError(f"{split}: the identifier columns do not line up with the items")
        if set(g.tolist()) != set(c for c, s in split_of.items() if s == split):
            raise ValueError(f"{split}: chromosomes {sorted(set(g.tolist()))} are not the declared ones")
        pairs = {(int(a), int(b)) for a, b in zip(bait, other)}
        if len(pairs) != len(y):
            raise ValueError(f"{split}: a directional design pair appears twice")
        if len({(min(p), max(p)) for p in pairs}) != len(pairs):
            raise ValueError(f"{split}: a pair appears in both directions")
        for j, f in enumerate(FEATURES):
            if f in MASKS and set(np.unique(X[:, j]).tolist()) - {0.0, 1.0}:
                raise ValueError(f"{split}: the mask {f} is not 0/1")
        np.savez_compressed(out / f"{split}.npz", X=X, y=y, group=g, bait=bait, other_end=other)
        anchors[split] = set(bait.tolist()) | set(other.tolist())
        counts = {c: {"n": int((g == c).sum()), "positive": int((y[g == c] == 1).sum())}
                  for c in sorted(set(g.tolist()))}
        split_meta[split] = {
            "chromosomes": sorted(set(g.tolist())), "units": int(len(set(g.tolist()))),
            "n": int(len(y)), "positive": int((y == 1).sum()), "negative": int((y == 0).sum()),
            "prevalence": float((y == 1).mean()),
            "distinct_promoter_baits": int(len(set(bait.tolist()))),
            "distinct_enhancer_other_ends": int(len(set(other.tolist()))),
            "per_chromosome": counts}
    shared = {f"{a}|{b}": len(anchors[a] & anchors[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if any(shared.values()):
        raise ValueError(f"a fragment anchors pairs in two splits: {shared}")
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    sd, den = built["design_window"], built["denominator"]
    pairs_file = Path(paths["pairs"])
    return {
        "task": "enhancer_promoter_contact", "pid": "3DG-03", "domain": "3DG",
        "what": ("a promoter / putative-enhancer fragment pair of the monocyte promoter-capture Hi-C design -> a "
                 "detected CHiCAGO contact (1) against not detected in this assay (0); AUPRC at the natural "
                 "prevalence; one item is one directional design pair"),
        "classes": CLASSES,
        "label": {"rule": (f"the stored monocyte CHiCAGO score of the authors' object: >= {SCORE_CUTOFF:g} is 1, "
                           f"< {SCORE_CUTOFF:g} is 0, among pairs with a stored row, N > 0 and a finite score"),
                  "classes": CLASSES, "cutoff": SCORE_CUTOFF, "cutoff_source": "the published CHiCAGO convention",
                  "unknown": ("a design pair absent from the stored object (no read evidence at all), or whose row "
                              "has N = 0 or a non-finite score, is unknown: counted and left out of the arrays, "
                              "never a negative")},
        "features": list(FEATURES), "n_features": len(FEATURES),
        "feature_definition": ("the capture design's own pair distance and, at both fragments, the overlap and "
                               "the measured peak signalValue of two independent BLUEPRINT monocyte histone "
                               "marks; continuous inputs are standardized with the training mean and standard "
                               "deviation, the two masks are left as 0/1"),
        "feature_train_p01_p50_p99": built["scaled_train_percentiles"],
        "feature_train_raw_p01_p50_p99": built["raw_train_percentiles"],
        "scaling": {"fitted_on": "train", "per_feature": built["scaling_train_only"],
                    "masks_not_scaled": list(MASKS)},
        "missing_rule": ("a promoter fragment with no peak of a mark gets the training mean of that feature and "
                         "its mask is 0; the candidate enhancer fragments carry both marks by construction"),
        "missing_mark_items": {k: v for k, v in built["missing_mark_counts"].items() if v},
        "imputation_train_only": built["imputation_train_only"],
        "not_inputs": ["the CHiCAGO score, N and the replicate counts N.1-N.3, and every other CHiCAGO fit or QC "
                       "field", "the fragment length (a detectability covariate of the caller)",
                       "any other cell type's contact data", "the fragment ids, chromosome and coordinates"],
        "stored_not_inputs": ["bait", "other_end", "group"],
        "split": split_meta,
        "split_rule": ("whole autosomes, shared with 3DG-01: dev chr3, 8, 16, 21; test chr2, 6, 12, 18, 22; train "
                       "the remaining thirteen. Every pair is cis, so a fragment that anchors several pairs stays "
                       "in one split"),
        "shared_anchors_between_splits": shared,
        "unit": "chromosome", "group": "the pair's autosome, stored as its number without a 'chr' prefix",
        "enhancer_definition": ("a putative active enhancer interval is a common genomic interval of the merged "
                                "H3K4me1 cover and the merged H3K27ac cover of BLUEPRINT C000S5H2 classical "
                                "monocytes; an other-end fragment is eligible when it overlaps at least one such "
                                "interval and overlaps no +/-2 kb window around any Ensembl GRCh37.75 transcript "
                                "TSS"),
        "enhancer_universe": built["enhancer_universe"],
        "flow": {
            "stored_object_rows": STORED_ROWS, "stored_object_rows_with_reads": STORED_ROWS,
            "proxOE_design_pairs": PROXOE_PAIRS,
            "design_window_pairs": sd["design_window_rows"],
            "design_window_observed_finite_score": sd["observed_finite_score"],
            "design_window_absent_unknown": sd["absent_unknown"],
            "enhancer_restricted_design_pairs": den["enhancer_restricted_design_pairs"],
            "eligible": den["observed_finite_score"],
            "eligible_positive": den["label_1"], "eligible_negative": den["label_0"],
            "prevalence": den["prevalence_among_observed"],
            "unknown_absent_from_object": den["unknown_absent_from_object"],
            "unknown_observed_but_unusable": den["unknown_observed_but_no_read_or_nonfinite_fit"],
            "unknown_share_of_the_denominator": den["unknown_share_of_the_denominator"]},
        "dedup_rule": ("one item per directional design pair (baitID, otherEndID); the design's proximal-pair "
                       "list holds each once and the other end is never a bait, so no reverse duplicate exists"),
        "source": {
            "contact_object": {
                "what": ("the monocyte CHiCAGO object of Javierre et al. 2016 (Cell 167:1369), three merged "
                         "replicates; OSF project u8tzp, CC BY 4.0; the gunzip of its two published parts"),
                "file": RDS[0], "bytes": RDS[1], "sha256": RDS[2],
                "parts": [{"url": DOWNLOADS[k][0], "file": DOWNLOADS[k][1], "bytes": DOWNLOADS[k][2],
                           "sha256": DOWNLOADS[k][3]} for k in ("rds_part0", "rds_part1")]},
            "design": {"url": DOWNLOADS["design"][0], "file": DOWNLOADS["design"][1],
                       "bytes": DOWNLOADS["design"][2], "sha256": DOWNLOADS["design"][3],
                       **{k: {"file": DESIGN_FILES[k][0], "bytes": DESIGN_FILES[k][1], "sha256": DESIGN_FILES[k][2]}
                          for k in ("rmap", "baitmap")}},
            "annotation": {k: {"url": DOWNLOADS[k][0], "file": DOWNLOADS[k][1], "bytes": DOWNLOADS[k][2],
                               "sha256": DOWNLOADS[k][3]} for k in ("h3k4me1", "h3k27ac", "gtf")},
            "design_window_export": {"file": pairs_file.name, "rows": sd["design_window_rows"],
                                     "sha256": sha256_file(pairs_file),
                                     "made_by": "biowsp/data/scripts/hic_pchic_design_window.R"}},
    }
