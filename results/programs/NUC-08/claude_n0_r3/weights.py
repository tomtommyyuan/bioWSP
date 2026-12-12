"""Hand-set detector of H3K36me3-marked 1-kb windows (K562), no training.

Biology used:
  * H3K36me3 is deposited co-transcriptionally (SETD2 riding on elongating Pol II) over the bodies of
    expressed genes, most strongly towards exons and 3' ends. Gene bodies sit in gene-dense, GC-rich
    isochores, whereas the unmarked majority of the genome is dominated by AT-rich, gene-poor DNA
    (gene deserts, LINE-rich regions, lamina-associated domains).
  * Alu SINEs are strongly enriched in gene-rich, GC-rich, transcribed (intronic) DNA -> positive evidence.
  * CpG-island promoters are GC-rich but *depleted* of H3K36me3 (H3K4me3/KDM2 territory), and gene bodies
    are heavily CpG-methylated (CpG-depleted); a high CpG density at a given GC content is negative evidence.
  * Highly repetitive, unmappable sequence (satellites such as (GGAAT)n / HSATII, alpha satellite)
    cannot carry called ChIP-seq peaks -> negative evidence.
"""
import numpy as np

BASES = "ACGT"
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}

# AluY consensus (left + right monomer, without the poly-A tail); old Alus diverge ~10-20%,
# handled by a match threshold.
ALU = ("GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACGAGGTCAGGAGATCGAGACCAT"
       "CCCGGCTAAAACGGTGAAACCCCGTCTCTACTAAAAATACAAAAAATTAGCCGGGCGTGGTGGCGGGCGCCTGTAGTCCCAGCTAC"
       "TCGGGAGGCTGAGGCAGGAGAATGGCGTGAACCCGGGAGGCGGAGCTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTG"
       "GGCGACAGAGCGAGACTCCGTCTC")

ALU_SEGMENTS = [
    "GGCTCACGCCTGTAATCCCAGCACTTTGGGAG",
    "GAGGCCGAGGCGGGCGGATCACGAGGTCAGGA",
    "GAGACCATCCCGGCTAAAACGGTGAAACCCCG",
    "TCTCTACTAAAAATACAAAAAATTAGCCGGGC",
    "GCCTGTAGTCCCAGCTACTCGGGAGGCTGAGG",
    "CAGGAGAATGGCGTGAACCCGGGAGGCGGAGC",
    "TTGCAGTGAGCCGAGATCGCGCCACTGCACTC",
    "CACTGCACTCCAGCCTGGGCGACAGAGCGAGA",
]

# Satellite repeats (unmappable, never peaks): HSATII/III-like (GGAAT)n and (CATTC)n is its revcomp.
SATELLITES = [
    "GGAATGGAATGGAATGGAATGGAATGGAATGG",
]

SEQ_LEN = 1000


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def onehot_match(s):
    w = np.zeros((len(s), 4))
    for i, c in enumerate(s):
        w[i, BASES.index(c)] = 1.0
    return w


def motif_filter(s, min_match, pool="max"):
    """relu(#matches - (min_match-1)) / (len - min_match + 1): 0 below threshold, 1 for a perfect match."""
    w = len(s)
    scale = float(w - min_match + 1)
    return {"weight": onehot_match(s) / scale, "bias": -(min_match - 1) / scale,
            "pool": pool, "start": 0, "end": SEQ_LEN - w + 1}


def build(features, classes):
    filters, coefs = [], []

    # 1) GC fraction of the window (mean over all positions; N rows count as 0).
    gc = np.zeros((1, 4)); gc[0, 1] = gc[0, 2] = 1.0
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": SEQ_LEN})
    coefs.append(14.0)          # ~ +1 logit per +0.07 GC (one s.d. of 1-kb GC content)

    # 2) CpG dinucleotide density: relu(C at j + G at j+1 - 1) = 1 exactly at a CpG.
    cg = np.zeros((2, 4)); cg[0, 1] = 1.0; cg[1, 2] = 1.0
    filters.append({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": SEQ_LEN - 1})
    coefs.append(-40.0)         # CpG islands (promoters) are unmarked; offsets their high GC

    # 3) Alu elements, both orientations (max-pooled presence of each segment).
    for seg in ALU_SEGMENTS:
        for s in (seg, revcomp(seg)):
            filters.append(motif_filter(s, min_match=22))
            coefs.append(0.10)

    # 4) Satellite repeats (unmappable) -> negative.
    for seg in SATELLITES:
        for s in (seg, revcomp(seg)):
            filters.append(motif_filter(s, min_match=24, pool="mean"))
            coefs.append(-20.0)   # mean-pooled: a 1-kb satellite array gives ~0.5-1 -> strongly negative

    coefs = np.asarray(coefs)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = coefs / 2.0
    V[0] = -coefs / 2.0
    # centre: genome-average window (GC ~0.41, CpG ~0.01) sits near score 0
    offset = 14.0 * 0.42 - 40.0 * 0.01 + 0.10 * 1.0
    b = np.array([offset / 2.0, -offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
