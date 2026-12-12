"""Hand-written enhancer detector (no training).

score = composition terms (GC content, CpG density, A/T homopolymer runs)
      + counts of transcription-factor binding motifs typical of enhancers
      - presence of Alu / (CA)n repeats (common in background, rare as cCREs).
All numbers are prior guesses written as constants.
"""
import numpy as np

L = 400
BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
        "W": "W", "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

# Global knobs (constants).
USE_MOTIFS = True
USE_REPEATS = True
GC_COEF = 30.0        # score per unit GC fraction
CPG_PER_SITE = 0.25   # score per CpG
MOTIF_SCALE = 3.0   # multiplies every motif log-odds

# (IUPAC consensus, log-odds per occurrence, tolerated mismatches)
MOTIFS = [
    ("TGASTCA", 0.8, 0),             # AP-1 (FOS/JUN)
    ("TGACGTCA", 0.5, 0),            # CREB/ATF
    ("CCGGAAGY", 0.5, 0),            # ETS (class I, GABPA/ELK/ETS1)
    ("GAGGAAGT", 0.2, 0),            # ETS (PU.1/SPI1-like)
    ("CCGCGNGGNGGCAG", 1.2, 2),      # CTCF core
    ("CACGTG", 0.3, 0),              # E-box (MYC/MAX, USF, CLOCK)
    ("CAGCTG", 0.15, 0),             # E-box (bHLH tissue factors)
    ("GGGGCGGGG", 0.3, 0),           # SP/KLF GC box
    ("GCGCATGCGC", 0.6, 1),          # NRF1
    ("TTGCGCAA", 0.4, 1),            # C/EBP
    ("AGATAA", 0.1, 0),              # GATA
    ("TGTTTAC", 0.12, 0),            # FOX
    ("TGTGGTT", 0.15, 0),            # RUNX
    ("CATTCC", 0.1, 0),              # TEAD
    ("GGGRNTTTCC", 0.4, 0),          # NF-kB
    ("TGACCTTG", 0.2, 0),            # nuclear receptor half site (ERR/SF1)
    ("AGGTCANNNTGACCT", 0.6, 2),     # ERE / IR3 nuclear receptor
    ("ATGCAAAT", 0.3, 0),            # Octamer (POU)
    ("CTTTGAT", 0.1, 0),             # TCF/LEF
    ("GCCATNTT", 0.2, 0),            # YY1
    ("TGCTGASTCAGCA", 0.5, 1),       # MAF/NFE2 (MARE)
    ("GCCNNNGGC", 0.15, 0),          # AP-2
    ("RRRCATGYYYRRRCATGYYY", 0.5, 3),  # p53 family
    ("GTTGCCATGGCAAC", 0.5, 2),      # RFX
    ("TTGGCNNNNNGCCAA", 0.4, 1),     # NFI
    ("GTTAATNATTAAC", 0.4, 1),       # HNF1
    ("AGGTCAAAGGTCA", 0.3, 1),       # HNF4 / DR1
]

# Alu (AluS-like) consensus; 31-bp segments of it are matched with CpG decay
# tolerated (CG -> YR) and up to ALU_MM mismatches.
ALU = ("GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACGAGG"
       "TCAGGAGATCGAGACCATCCCGGCTAAAACGGTGAAACCCCGTCTCTACTAAAAATACAAAAAATTAG"
       "CCGGGCGTGGTGGCGGGCGCCTGTAGTCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATGGCGTGAACC"
       "CGGGAGGCGGAGCTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACT"
       "CCGTCTCAAAAAAA")
ALU_STARTS = [0, 31, 62, 85, 150, 190, 230]
ALU_W = 31
ALU_MM = 8
ALU_COEF = -1.5
OFFSET_SHIFT = 1.5    # lowers the decision threshold (calibration only)


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def iupac_filter(motif, mismatches=0):
    """+1 for allowed base(s), -1 otherwise, 0 at N.  Scaled so an exact match
    gives activation 1 and the activation falls linearly to 0 just beyond
    `mismatches` mismatches."""
    w = np.zeros((len(motif), 4))
    n_spec = 0
    for j, ch in enumerate(motif):
        allowed = IUPAC[ch]
        if len(allowed) == 4:
            continue
        n_spec += 1
        for c, b in enumerate(BASES):
            w[j, c] = 1.0 if b in allowed else -1.0
    bias = -(n_spec - 1.0 - 2.0 * mismatches)
    s = 1.0 + 2.0 * mismatches
    return w / s, float(bias) / s


def build(features, classes):
    filters = []
    coefs = []  # contribution to score (logit[1]-logit[0]) per unit of p_k

    def add(w, bias, pool, coef, start=0, end=None):
        width = w.shape[0]
        if end is None:
            end = L - width + 1
        filters.append({"weight": np.asarray(w, float), "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        coefs.append(float(coef))

    center = 0.0

    # ---- composition -------------------------------------------------------
    # GC fraction (mean over the window). Enhancers ~0.50 vs background ~0.40.
    add(np.array([[0.0, 1.0, 1.0, 0.0]]), 0.0, "mean", GC_COEF)
    center += GC_COEF * 0.45

    # CpG density (mean pool -> frequency; times positions -> count).
    w, b0 = iupac_filter("CG")
    add(w, b0, "mean", CPG_PER_SITE * (L - 1))
    center += CPG_PER_SITE * 6.0

    # Long A / T homopolymers: repeat tails and AT-rich background.
    for k in ("AAAAAA", "TTTTTT"):
        w, b0 = iupac_filter(k)
        add(w, b0, "mean", -0.1 * (L - 5))
        center += -0.1 * 2.0

    # ---- TF motifs (counts) -------------------------------------------------
    if USE_MOTIFS:
        for motif, lo, mm in MOTIFS:
            rc = revcomp(motif)
            strands = [motif] if rc == motif else [motif, rc]
            for s in strands:
                w, b0 = iupac_filter(s, mm)
                add(w, b0, "mean", MOTIF_SCALE * lo * (L - len(s) + 1))

    # ---- repeats (presence, max pool) --------------------------------------
    if USE_REPEATS:
        for st in ALU_STARTS:
            seg = ALU[st:st + ALU_W].replace("CG", "YR")
            for s in (seg, revcomp(seg)):
                w, b0 = iupac_filter(s, ALU_MM)
                add(w, b0, "max", ALU_COEF)
        for s in ("CACACACACACACA", "TGTGTGTGTGTGTG"):
            w, b0 = iupac_filter(s, 2)
            add(w, b0, "max", -1.0)

    center -= OFFSET_SHIFT
    K = len(filters)
    assert K <= 64, K
    coef = np.array(coefs)
    V = np.zeros((2, K))
    V[1] = coef / 2.0
    V[0] = -coef / 2.0
    b = np.array([center / 2.0, -center / 2.0])  # score offset = -center
    return {"filters": filters, "V": V, "b": b}
