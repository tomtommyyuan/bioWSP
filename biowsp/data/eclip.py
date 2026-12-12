"""RBFOX2 eCLIP (ENCODE, Van Nostrand et al. 2020): RNA-03.

A positive is a 101-nt RNA window centred on a reproducible (IDR) eCLIP peak of RBFOX2. A negative is centred on a
read cluster of the same experiment (evidence that the region is transcribed and covered) that is not enriched over
the size-matched input (log2 fold change <= 1 and -log10 p <= 1) and lies at least 100 nt from any reproducible peak
or enriched cluster on the same strand. Negatives are matched four to a positive on compartment, G+C bin (steps of
0.05) and cluster width inside every split, so every split has one positive in five.

Compartment is where the window's midpoint falls among the same-strand transcripts of GENCODE basic 44 (CDS, 3' UTR,
5' UTR, non-coding exon, intron, intergenic). The unit is the gene locus (same-strand overlapping genes; an
intergenic window's unit is its 100-kb bin). K562 loci go 80/20 to train and dev by a hash; HepG2 windows are
`test` when their locus is absent from the K562 windows and `repeated_test` otherwise.
"""
from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path

import numpy as np

from ..families import RNA, encode
from . import fetch, raw
from ._csv import exact_column
from ._genome import GENCODE, GENCODE_SHA256, gencode_gtf, grch38_fasta

EXPERIMENT = {"K562": ("RBFOX2_K562_ENCSR756CKJ", "ENCFF206RIM", ("ENCFF910WLP", "ENCFF779OIO")),
              "HepG2": ("RBFOX2_HepG2_ENCSR987FTF", "ENCFF871NYM", ("ENCFF390PJW", "ENCFF082QGS"))}
SHA256 = {"ENCFF206RIM": "37c5f61cfcc7e8f180d9921c2b4d8caea8b87f30b1a4a5e434573bc16982e279",
          "ENCFF910WLP": "4f6ebb7fbde361b2d3f2f13fe6029132b1ba2ad5f4b52b3ff322c2ac1c3a420b",
          "ENCFF779OIO": "a3888c5102e0585e36c5d25fd1b569a58e5a9a67b8589a70d1ead9d6bb57b175",
          "ENCFF871NYM": "3adab584dfb5979f94b1320f931e5c2437816df3a220e1824478cf68bc679997",
          "ENCFF390PJW": "a3c99b2c28b9387f18ffaf89d2763e9a7c6eac3dcf0f5892166254a8d1c82506",
          "ENCFF082QGS": "db4b49e1d6900de73be4cfff151a2ba5eb95843357f01e5b217e0fad9d3ebab9"}
MAIN = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
LENGTH, PER_POSITIVE, SEED = 101, 4, 0
UNENRICHED, ENRICHED, MARGIN, BIN, GC_STEP = 1.0, 3.0, 100, 100_000, 0.05
COMPARTMENTS = ("CDS", "3' UTR", "5' UTR", "non-coding exon", "intron", "intergenic")
WIDTH_BINS = (0, 30, 45, 60, 80, 110, 10 ** 9)
COLS = ["chrom", "start", "end", "name", "score", "strand", "l2fc", "mlog10p", "q", "peak"]
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def _bed(folder: str, accession: str) -> Path:
    """One ENCODE eCLIP peak file (bed narrowPeak, GRCh38)."""
    return fetch(f"https://www.encodeproject.org/files/{accession}/@@download/{accession}.bed.gz",
                 raw("rna", "encode_eclip", folder, f"{accession}.bed.gz"), SHA256[accession])


def _hash01(key: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:16], 16) / 2 ** 64


class _Intervals:
    """Merged, sorted intervals per (chromosome, strand), answering: is this position inside one, and which."""

    def __init__(self, rows):                       # rows: iterable of (chrom, strand, start, end, label)
        by: dict = {}
        for chrom, strand, start, end, label in rows:
            by.setdefault((chrom, strand), []).append((int(start), int(end), label))
        self.lo, self.hi, self.label = {}, {}, {}
        for key, iv in by.items():
            iv.sort()
            lo, hi, lab = [iv[0][0]], [iv[0][1]], [iv[0][2]]
            for s, e, name in iv[1:]:
                if s <= hi[-1]:                     # overlapping: one interval, named by its first member
                    hi[-1] = max(hi[-1], e)
                else:
                    lo.append(s); hi.append(e); lab.append(name)  # noqa: E702
            self.lo[key], self.hi[key], self.label[key] = np.array(lo), np.array(hi), np.array(lab, dtype=object)

    def find(self, chrom, strand, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(inside, label) for 1-based positions on one chromosome and strand."""
        key = (chrom, strand)
        if key not in self.lo:
            return np.zeros(len(pos), bool), np.full(len(pos), None, dtype=object)
        i = np.searchsorted(self.lo[key], pos, side="right") - 1
        ok = (i >= 0) & (pos <= self.hi[key][np.maximum(i, 0)])
        return ok, np.where(ok, self.label[key][np.maximum(i, 0)], None)


def _annotation(gtf: Path):
    """GENCODE basic -> the gene loci and the five kinds of transcribed interval, each as `_Intervals`."""
    gene, exon, cds, utr3, utr5 = [], [], [], [], []
    cds_span: dict = {}
    utr_rows, coding = [], set()
    rx = {k: re.compile(k + r' "([^"]+)"') for k in ("gene_id", "gene_name", "transcript_id", "gene_type")}
    with gzip.open(gtf, "rt", encoding="utf-8") as f:
        for line in f:
            if line[0] == "#":
                continue
            c = line.rstrip("\n").split("\t")
            if c[0] not in MAIN or c[2] not in ("gene", "exon", "CDS", "UTR"):
                continue
            start, end, strand = int(c[3]), int(c[4]), c[6]
            if c[2] == "gene":
                gene.append((c[0], strand, start, end, rx["gene_name"].search(c[8]).group(1)))
                continue
            tid = rx["transcript_id"].search(c[8]).group(1)
            if c[2] == "exon":
                exon.append((c[0], strand, start, end, tid))
            elif c[2] == "CDS":
                cds.append((c[0], strand, start, end, tid))
                coding.add(tid)
                lo, hi = cds_span.get(tid, (start, end))
                cds_span[tid] = (min(lo, start), max(hi, end))
            else:
                utr_rows.append((c[0], strand, start, end, tid))
    for chrom, strand, start, end, tid in utr_rows:              # a UTR is 5' or 3' by its side of the CDS
        if tid not in cds_span:
            continue
        lo, hi = cds_span[tid]
        before = end < lo
        (utr5 if before == (strand == "+") else utr3).append((chrom, strand, start, end, tid))
    noncoding = [r for r in exon if r[4] not in coding]
    return {"locus": _Intervals(gene), "CDS": _Intervals(cds), "3' UTR": _Intervals(utr3),
            "5' UTR": _Intervals(utr5), "non-coding exon": _Intervals(noncoding), "exon": _Intervals(exon),
            "n_genes": len(gene)}


def _annotate(df, ann):
    """Adds `compartment` and `unit` to a frame of stranded windows, from the midpoint."""
    comp = np.full(len(df), "intergenic", dtype=object)
    unit = np.empty(len(df), dtype=object)
    mid = ((df.start + 1 + df.end) // 2).to_numpy()                      # BED is 0-based half-open; GTF is 1-based
    for (chrom, strand), idx in df.groupby(["chrom", "strand"]).indices.items():
        pos = mid[idx]
        inside, name = ann["locus"].find(chrom, strand, pos)
        c = np.where(inside, "intron", "intergenic").astype(object)
        for kind in ("non-coding exon", "5' UTR", "3' UTR", "CDS"):      # later kinds take precedence
            hit, _ = ann[kind].find(chrom, strand, pos)
            c[hit] = kind
        comp[idx] = c
        unit[idx] = [f"{n}|{chrom}{strand}" if ok else f"intergenic|{chrom}{strand}:{p // BIN}"
                     for ok, n, p in zip(inside, name, pos)]
    return df.assign(compartment=comp, unit=unit, mid=mid)


def _read(path, cell):
    import pandas as pd

    d = pd.read_csv(path, sep="\t", names=COLS, usecols=range(8))
    text = pd.read_csv(path, sep="\t", names=COLS, usecols=["l2fc", "mlog10p"], dtype=str)
    for c in ("l2fc", "mlog10p"):
        d[c] = exact_column(d[c], text[c])
    return d[d.chrom.isin(MAIN)].assign(cell=cell, width=lambda x: x.end - x.start)


def _near(a, b, margin: int) -> np.ndarray:
    """For each window of `a`, whether a same-strand window of `b` lies within `margin` nt of it."""
    out = np.zeros(len(a), bool)
    for key, idx in a.groupby(["chrom", "strand"]).indices.items():
        other = b[(b.chrom == key[0]) & (b.strand == key[1])]
        if not len(other):
            continue
        s = np.sort(other.start.to_numpy())
        e = np.sort(other.end.to_numpy())
        lo, hi = a.start.to_numpy()[idx] - margin, a.end.to_numpy()[idx] + margin
        # an interval of b overlaps [lo, hi) unless it ends before lo or starts after hi
        out[idx] = (np.searchsorted(s, hi, side="left") - np.searchsorted(e, lo, side="right")) > 0
    return out


def _windows(df, fasta) -> list[str]:
    """The RNA of each window, 5' to 3': 101 nt centred on the midpoint, in the strand the cluster is on."""
    h = LENGTH // 2
    out = []
    for chrom, mid, strand in zip(df.chrom, df.mid, df.strand):
        s = str(fasta[chrom][mid - 1 - h: mid + h]).upper()
        if strand == "-":
            s = s.translate(COMPLEMENT)[::-1]
        out.append(s.replace("T", "U"))
    return out


def _stratum_pools(values, rng: np.random.Generator) -> dict:
    """Shuffled row indices per stratum, in sorted stratum order (independent of Python's hash seed)."""
    return {key: list(rng.permutation(np.flatnonzero((values == key).to_numpy())))
            for key in sorted(set(values))}


def prepare_rbp_eclip(out: Path) -> dict:
    import pandas as pd
    import pyfaidx

    beds = {acc: _bed(folder, acc) for folder, idr, reps in EXPERIMENT.values() for acc in (idr, *reps)}
    gtf = gencode_gtf()
    ann = _annotation(gtf)
    fasta = pyfaidx.Fasta(str(grch38_fasta()), as_raw=True)
    rng = np.random.default_rng(SEED)
    pools, census = {}, {}
    for cell, (folder, idr, reps) in EXPERIMENT.items():
        pos = _read(beds[idr], cell)
        clusters = pd.concat([_read(beds[r], cell).assign(replicate=r) for r in reps])
        enriched = clusters[(clusters.l2fc >= ENRICHED) & (clusters.mlog10p >= ENRICHED)]
        cand = clusters[(clusters.l2fc <= UNENRICHED) & (clusters.mlog10p <= UNENRICHED)]
        n_cand = len(cand)
        cand = cand[~_near(cand, pos, MARGIN) & ~_near(cand, enriched, MARGIN)]
        # one candidate per place: the two replicates call overlapping clusters, and a region is one region
        cand = cand.sort_values(["chrom", "strand", "start"]).reset_index(drop=True)
        keep, last = np.ones(len(cand), bool), {}
        for i, (c, s, a, b) in enumerate(zip(cand.chrom, cand.strand, cand.start, cand.end)):
            if (c, s) in last and a < last[(c, s)] + LENGTH:
                keep[i] = False
            else:
                last[(c, s)] = b
        cand = cand[keep]
        pos, cand = _annotate(pos, ann), _annotate(cand, ann)
        for df in (pos, cand):                      # the window itself, and the share of G and C in it
            df["seq"] = _windows(df, fasta)
            df["gc"] = [(w.count("G") + w.count("C")) / max(1, len(w)) for w in df.seq]
        pools[cell] = (pos.assign(y=1), cand.assign(y=0))
        census[cell] = {"reproducible_peaks_on_chr1_22_X": int(len(pos)),
                        "clusters_in_both_replicate_files": int(len(clusters)),
                        "enriched_clusters": int(len(enriched)), "unenriched_clusters": int(n_cand),
                        "unenriched_and_away_from_any_peak_or_enriched_cluster_one_per_place": int(len(cand)),
                        "positive_compartments": {k: int(v) for k, v in pos.compartment.value_counts().items()},
                        "candidate_compartments": {k: int(v) for k, v in cand.compartment.value_counts().items()},
                        "positive_width_median": int(pos.width.median()),
                        "candidate_width_median": int(cand.width.median()),
                        "positive_gc_mean": round(float(pos.gc.mean()), 4),
                        "candidate_gc_mean": round(float(cand.gc.mean()), 4)}

    # Which part a locus belongs to. K562 loci go to train or dev by a hash. A HepG2 locus is "repeated" if any
    # *selected* K562 window is in it, so K562 is matched first and its loci are known before HepG2 is divided.
    def gc_bin(df):
        return np.floor(df.gc.to_numpy() / GC_STEP + 1e-9).astype(int)

    def stratum(df):                               # compartment, G+C bin and width bin: the full match
        return list(zip(df.compartment, gc_bin(df), np.digitize(df.width, WIDTH_BINS)))

    def looser(df):                                # compartment and G+C bin: what a negative must share at least
        return list(zip(df.compartment, gc_bin(df)))

    chosen, matching, k_units = [], {}, set()
    for cell in ("K562", "HepG2"):
        pos, cand = pools[cell]
        where = ((lambda u: "train" if _hash01(u) < 0.80 else "dev") if cell == "K562"
                 else (lambda u: "repeated_test" if u in k_units else "test"))
        pos = pos.assign(part=[where(u) for u in pos.unit], stratum=stratum(pos), looser=looser(pos))
        cand = cand.assign(part=[where(u) for u in cand.unit], stratum=stratum(cand), looser=looser(cand))
        for name, p in pos.groupby("part"):
            pool = cand[cand.part == name]
            taken = np.zeros(len(pool), bool)
            by_s = _stratum_pools(pool.stratum, rng)
            by_c = _stratum_pools(pool.looser, rng)
            picks, kept, widened = [], [], 0
            for i, (s, c) in enumerate(zip(p.stratum, p.looser)):
                got, used_fallback = [], False
                for tier, src in enumerate((by_s.get(s, []), by_c.get(c, []))):   # all three, else compartment and G+C
                    while src and len(got) < PER_POSITIVE:
                        j = src.pop()
                        if not taken[j]:
                            taken[j] = True
                            got.append(j)
                            used_fallback |= tier == 1
                if len(got) == PER_POSITIVE:                            # a positive with too few matches is dropped
                    picks += got
                    kept.append(i)
                    widened += used_fallback
            matching[name] = {"positives": int(len(p)), "kept": int(len(kept)),
                              "dropped_for_want_of_matched_negatives": int(len(p) - len(kept)),
                              "kept_with_a_negative_matched_without_width": int(widened)}
            part_rows = pd.concat([p.iloc[kept], pool.iloc[picks]]).assign(part=name)
            chosen.append(part_rows)
            if cell == "K562":
                k_units |= set(part_rows.unit)
    allw = pd.concat(chosen, ignore_index=True)

    per = {}
    for split in ("train", "dev", "test", "repeated_test"):
        sub = allw[allw.part == split].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        seqs = list(sub.seq)
        np.savez_compressed(out / f"{split}.npz", X=encode(seqs, RNA, LENGTH), gc=sub.gc.to_numpy(np.float64),
                            y=sub.y.to_numpy(np.int64), group=sub.unit.to_numpy(str), seq=np.array(seqs),
                            compartment=sub.compartment.to_numpy(str), width=sub.width.to_numpy(np.int64),
                            chrom=sub.chrom.to_numpy(str), strand=sub.strand.to_numpy(str),
                            mid=sub.mid.to_numpy(np.int64), l2fc=sub.l2fc.to_numpy(np.float64),
                            mlog10p=sub.mlog10p.to_numpy(np.float64), cell=sub.cell.to_numpy(str))
        y = sub.y.to_numpy()
        per[split] = {"n": int(len(sub)), "positive": int(y.sum()), "prevalence": float(y.mean()),
                      "units": int(sub.unit.nunique()), "units_with_a_positive": int(sub[sub.y == 1].unit.nunique()),
                      "cell": str(sub.cell.iloc[0]),
                      "compartment_positive": {k: int(v) for k, v in sub[sub.y == 1].compartment.value_counts().items()},
                      "compartment_negative": {k: int(v) for k, v in sub[sub.y == 0].compartment.value_counts().items()},
                      "width_median_positive": int(sub[sub.y == 1].width.median()),
                      "width_median_negative": int(sub[sub.y == 0].width.median()),
                      "gc_mean_positive": round(float(sub[sub.y == 1].gc.mean()), 4),
                      "gc_mean_negative": round(float(sub[sub.y == 0].gc.mean()), 4),
                      "ambiguous_bases": int(sum(s.count("N") for s in seqs)), **matching[split]}
    files = {str(p.relative_to(raw())): SHA256[acc] for acc, p in beds.items()}
    return {"task": "rbp_eclip",
            "source": {"name": "ENCODE eCLIP of RBFOX2 (Van Nostrand et al. 2020, Nature 583:711), experiments "
                               "ENCSR756CKJ (K562) and ENCSR987FTF (HepG2), GRCh38: the reproducible IDR peak set "
                               "and the two input-normalised replicate cluster sets of each; GENCODE basic "
                               "annotation release 44 for compartments and gene loci; the ENCODE GRCh38 no-alt "
                               "analysis set for the sequence",
                       "files": files | {GENCODE: GENCODE_SHA256}},
            "target": "1 if the window is centred on a reproducible (IDR) eCLIP peak of RBFOX2, 0 if it is centred "
                      "on a read cluster of the same experiment that is not enriched over the input",
            "absence_is_assay_defined": "a negative is a covered region the assay did not call, not proof that the "
                                        "protein cannot bind it",
            "negative_rule": {"unenriched": f"log2 fold change <= {UNENRICHED} and -log10 p <= {UNENRICHED} in the "
                                            f"replicate that called the cluster",
                              "kept_away_from": f"any reproducible peak, and any cluster of either replicate with "
                                                f"log2 fold change >= {ENRICHED} and -log10 p >= {ENRICHED}, by "
                                                f"{MARGIN} nt on the same strand",
                              "one_per_place": f"candidates closer than {LENGTH} nt on a strand are one candidate",
                              "matched_on": f"compartment, G+C content of the window in steps of {GC_STEP}, and "
                                            f"cluster-width bin; where the pool has too few of those, compartment "
                                            f"and G+C alone; a positive with fewer than four matches is dropped",
                              "width_bins": list(WIDTH_BINS[:-1]),
                              "not_matched": "read depth: the alignments are not part of this download, so being a "
                                             "cluster of the experiment is the only coverage evidence"},
            "prevalence": 1 / (1 + PER_POSITIVE),
            "census": census, "n": int(len(allw)), "split": per,
            "split_rule": "K562 loci are divided 80/20 into train and dev by a hash of the locus; HepG2 windows in "
                          "loci absent from K562 are the test split and those in loci K562 has are repeated_test. "
                          "Negatives are matched inside each split, so every split has exactly one positive in five.",
            "unit": "gene locus: the union of same-strand overlapping genes of GENCODE basic v44; an intergenic "
                    "window's unit is its 100-kb bin",
            "annotation_genes_on_chr1_22_X": ann["n_genes"],
            "alphabet": RNA, "length": LENGTH,
            "encoding": f"RNA letters, {LENGTH} positions centred on the peak or cluster midpoint, read 5' to 3' in "
                        f"the strand the cluster is on; an ambiguous base is no base",
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "pyfaidx": pyfaidx.__version__},
            "seed": SEED}


PREPARE = {"RNA-03": prepare_rbp_eclip}
