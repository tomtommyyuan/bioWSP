"""Hand-written enhancer detector (no training).

score = logits[1] - logits[0] is a hand-set linear combination of
  * base composition: GC fraction and CpG dinucleotide frequency (enhancer-like
    cCREs are open chromatin, GC/CpG richer than bulk genome, and proximal ELS
    sit near CpG-island promoters),
  * presence of binding sites of broadly used enhancer transcription factors
    (AP-1, ATF/CREB, ETS, SP/KLF, NRF1, YY1, CTCF, CEBP, TEAD, RUNX, FOX, GATA,
    NF-kB, STAT, MEF2, HNF1, OCT, E-box), scanned on both strands,
  * penalties for sequence classes depleted of cCREs: Alu repeats (GC/CpG rich
    but rarely called cCREs, partly through low mappability), poly-A/T tracts
    and (CA)n microsatellites.
"""
import numpy as np

L_SEQ = 400
BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
        "W": "W", "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D",
        "N": "N"}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_filter(seq, mismatches=0):
    """Filter whose relu output is 1 for an exact match, 1/(m+1) with m allowed
    mismatches (m <= `mismatches`), and 0 otherwise. Max-pooled over the window."""
    w = len(seq)
    F = np.zeros((w, 4))
    n_spec = 0
    for j, c in enumerate(seq):
        allowed = IUPAC[c]
        if allowed:
            n_spec += 1
            for b in allowed:
                F[j, BASES.index(b)] = 1.0
    bias = -(n_spec - mismatches - 1.0)
    scale = 1.0 / (mismatches + 1.0)
    return {"weight": F * scale, "bias": float(bias * scale), "pool": "max",
            "start": 0, "end": L_SEQ - w + 1}


def both_strands(seq):
    rc = revcomp(seq)
    return [seq] if rc == seq else [seq, rc]


# (consensus, allowed mismatches, weight on the enhancer score per strand-filter)
MOTIFS = [
    ("TGASTCA", 0, 0.7),            # AP-1 (FOS/JUN) - the most common enhancer motif
    ("TGACGTCA", 0, 0.5),           # ATF/CREB
    ("CCGGAAGT", 0, 0.5),           # ETS
    ("GGGGCGGGG", 1, 0.35),         # SP/KLF GC-box
    ("CCACGCCC", 0, 0.25),          # KLF
    ("GCGCATGCGC", 1, 0.4),         # NRF1
    ("AAGATGGCGGC", 1, 0.4),        # YY1
    ("CCASYAGRKGGCRS", 2, 0.4),     # CTCF core
    ("TTGCGCAA", 0, 0.4),           # C/EBP
    ("ACATTCCA", 0, 0.3),           # TEAD
    ("TGTGGTTT", 0, 0.25),          # RUNX
    ("TGTTTAC", 0, 0.2),            # FOX
    ("AGATAAG", 0, 0.2),            # GATA
    ("GGGRNTTTCC", 0, 0.3),         # NF-kB
    ("TTCCNGGAA", 0, 0.2),          # STAT
    ("CTAWWWWTAG", 0, 0.2),         # MEF2
    ("GTTAATNATTAAC", 1, 0.3),      # HNF1
    ("ATGCAAAT", 0, 0.2),           # OCT
    ("CACGTG", 0, 0.25),            # E-box (MYC/MAX, USF)
    ("CCAATCAG", 0, 0.15),          # NF-Y CCAAT box
    # depleted sequence classes
    ("TGTAATCCCAGCACTTTGGGAGGC", 7, -0.8),         # Alu left arm
    ("CCCAGCTACTCGGGAGGCTGAGGC", 7, -0.8),         # Alu right arm
    ("GGTGAAACCCCGTCTCTACTAAAAATAC", 8, -0.8),     # Alu middle
    ("CACTGCACTCCAGCCTGGGCGACAGAGCGAGA", 10, -0.8),  # Alu 3' end
    ("AAAAAAAAAAAA", 1, -0.3),                     # poly-A (both strands -> poly-T)
    ("CACACACACACA", 1, -0.3),                     # (CA)n / (TG)n
]

W_GC = 10.0      # per unit GC fraction
W_CPG = 50.0     # per CpG per bp
INTERCEPT = -(W_GC * 0.46 + W_CPG * 0.015) - 0.2


def build(features, classes):
    filters, weights = [], []

    # GC fraction: width-1 filter, mean pool
    filters.append({"weight": np.array([[0.0, 1.0, 1.0, 0.0]]), "bias": 0.0,
                    "pool": "mean", "start": 0, "end": L_SEQ})
    weights.append(W_GC)

    # CpG frequency: fires 1 exactly at a CG dinucleotide, mean pool
    F = np.zeros((2, 4))
    F[0, 1] = 1.0
    F[1, 2] = 1.0
    filters.append({"weight": F, "bias": -1.0, "pool": "mean",
                    "start": 0, "end": L_SEQ - 1})
    weights.append(W_CPG)

    for seq, mm, wt in MOTIFS:
        for s in both_strands(seq):
            filters.append(motif_filter(s, mm))
            weights.append(wt)

    K = len(filters)
    assert K <= 64
    V = np.zeros((2, K))
    pos = list(classes).index("enhancer")
    V[pos] = np.array(weights)
    b = np.zeros(2)
    b[pos] = INTERCEPT
    return {"filters": filters, "V": V, "b": b}
