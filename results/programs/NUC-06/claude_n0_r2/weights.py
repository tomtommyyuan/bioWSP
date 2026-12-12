"""Hand-written enhancer detector (no training).

Score = weighted sum of hand-designed sequence features:
  * base composition: mean GC fraction, CpG dinucleotide density, local GC-rich
    patches (bonus) and local AT-rich stretches (penalty);
  * presence (max-pooled match quality) of transcription-factor motifs that are
    common in enhancers across many cell types (AP-1, CRE, CTCF, ETS, SP/KLF,
    NRF1, NF-Y, C/EBP, NF-kB, RUNX, TEAD, GATA, FOX, HNF1, nuclear-receptor DR1,
    YY1, STAT, MEF2, E-boxes);
  * penalties for repeat-derived sequence that is GC/CpG-rich but rarely an
    enhancer: conserved Alu segments, (CA)n microsatellites, poly(A)/poly(T).
"""
import math

import numpy as np

L_WIN = 400
BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
        "W": "W", "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

# background base probabilities used only to centre the score (GC ~ 45.5 %)
BG_GC = 0.455
BG = {"A": (1 - BG_GC) / 2, "C": BG_GC / 2, "G": BG_GC / 2, "T": (1 - BG_GC) / 2}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_filter(iupac, tol=0):
    """+1 for an allowed base, -1 otherwise (N positions are 0).

    Output is 1 for a perfect match, decreasing by 2/(2*tol+1) per mismatch,
    and 0 once more than `tol` mismatches are present.
    """
    w = np.zeros((len(iupac), 4))
    n_inf = 0
    for j, ch in enumerate(iupac):
        allowed = IUPAC[ch]
        if len(allowed) == 4:
            continue
        n_inf += 1
        for c, b in enumerate(BASES):
            w[j, c] = 1.0 if b in allowed else -1.0
    top = 2 * tol + 1
    bias = -(n_inf - top)
    return w / top, bias / top


def match_prob(iupac):
    """Probability that a random background k-mer matches the IUPAC string exactly."""
    p = 1.0
    for ch in iupac:
        p *= sum(BG[b] for b in IUPAC[ch])
    return p


def expected_presence(seqs):
    """Approximate expected max-pooled value (exact-match presence) under background."""
    lam = 0.0
    for s in set(seqs):
        lam += match_prob(s) * (L_WIN - len(s) + 1)
    return 1.0 - math.exp(-lam)


def expected_relu_binom(n, p, thr):
    """E[relu(X/n - thr)] for X ~ Binomial(n, p)."""
    e = 0.0
    for k in range(n + 1):
        v = k / n - thr
        if v > 0:
            e += math.comb(n, k) * p ** k * (1 - p) ** (n - k) * v
    return e


# (name, IUPAC forward, also reverse strand?, mismatch tolerance, coefficient)
MOTIFS = [
    ("AP1", "TGASTCA", False, 0, 1.0),
    ("CRE", "TGACGTCA", False, 0, 0.7),
    ("CTCF", "CCASYAGRKGGCRS", True, 1, 0.9),
    ("ETS", "CCGGAAGY", True, 0, 0.6),
    ("SP_KLF", "GGGGCGGGG", True, 0, 0.4),
    ("NRF1", "GCGCAYGCGC", False, 0, 0.6),
    ("EBOX_CACGTG", "CACGTG", False, 0, 0.3),
    ("EBOX_CAGCTG", "CAGCTG", False, 0, 0.15),
    ("NFY", "RRCCAATSR", True, 0, 0.4),
    ("CEBP", "TTGCGCAA", False, 0, 0.5),
    ("NFKB", "GGGRNTTYCC", True, 0, 0.5),
    ("RUNX", "TGTGGTTW", True, 0, 0.3),
    ("TEAD", "CATTCCW", True, 0, 0.3),
    ("GATA", "AGATAAG", True, 0, 0.3),
    ("FOX", "TGTTTAC", True, 0, 0.25),
    ("HNF1", "GTTAATNATTAAC", False, 1, 0.5),
    ("NR_DR1", "AGGTCAAAGGTCA", True, 1, 0.5),
    ("YY1", "GCCATNTT", True, 0, 0.3),
    ("STAT", "TTCNNNGAA", False, 0, 0.2),
    ("MEF2", "CTAWWWWTAG", False, 0, 0.3),
]

# Repeat-derived sequence (penalised). Alu segments allow ~20 % divergence.
ALU_LEFT = "GGCTCACGCCTGTAATCCCAGCACTTTGGGAG"    # 32 bp, left monomer
ALU_RIGHT = "GTAGTCCCAGCTACTCGGGAGGCTGAGGCAGG"   # 32 bp, right monomer
REPEATS = [
    ("ALU_L", ALU_LEFT, True, 6, -0.7),
    ("ALU_R", ALU_RIGHT, True, 6, -0.7),
    ("CA_REPEAT", "CACACACACACACACA", True, 1, -0.6),
    ("POLY_A", "AAAAAAAAAAAAAAA", True, 1, -0.25),
]

C_GC = 10.0       # per unit GC fraction
C_CPG = 50.0      # per unit CpG density (~0.125 per CpG in the window)
C_GC_RICH = 6.0   # local GC > 65 % in 24 bp
C_AT_RICH = -6.0  # local AT > 72 % in 24 bp
MID_CPG = 0.015   # ~6 CpGs per 400 bp: between background (~4) and enhancers (~10+)


def full(f):
    return 0, L_WIN - f.shape[0] + 1


def build(features, classes):
    filters, coefs = [], []
    offset = 0.0  # expected contribution at the class boundary

    def add(weight, bias, pool, coef, centre):
        nonlocal offset
        s, e = full(weight)
        filters.append({"weight": np.asarray(weight, dtype=float), "bias": float(bias),
                        "pool": pool, "start": int(s), "end": int(e)})
        coefs.append(coef)
        offset += coef * centre

    # 1. mean GC fraction
    w = np.zeros((1, 4)); w[0, 1] = w[0, 2] = 1.0
    add(w, 0.0, "mean", C_GC, BG_GC)

    # 2. CpG density: 1 only at a C followed by G
    w = np.zeros((2, 4)); w[0, 1] = 1.0; w[1, 2] = 1.0
    add(w, -1.0, "mean", C_CPG, MID_CPG)

    # 3. local GC-rich patches
    n = 24
    w = np.zeros((n, 4)); w[:, 1] = w[:, 2] = 1.0 / n
    add(w, -0.65, "mean", C_GC_RICH, expected_relu_binom(n, BG_GC, 0.65))

    # 4. local AT-rich stretches
    w = np.zeros((n, 4)); w[:, 0] = w[:, 3] = 1.0 / n
    add(w, -0.72, "mean", C_AT_RICH, expected_relu_binom(n, 1 - BG_GC, 0.72))

    # 5. TF motifs and repeat penalties (max-pooled match quality)
    for name, seq, both, tol, coef in MOTIFS + REPEATS:
        seqs = [seq, revcomp(seq)] if both else [seq]
        if both and revcomp(seq) == seq:
            seqs = [seq]
        for s in seqs:
            w, b = motif_filter(s, tol)
            # each strand filter carries the full motif weight; centre on the
            # background presence rate of that strand's motif
            centre = expected_presence([s]) if tol == 0 else 0.0
            add(w, b, "max", coef, centre)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    bvec = np.array([0.0, -offset])
    return {"filters": filters, "V": V, "b": bvec}
