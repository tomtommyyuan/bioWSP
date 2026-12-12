"""Hand-written enhancer detector (no training).

Features (all strand-symmetric):
  * GC fraction (mean pooled) -- enhancer-like cCREs sit in GC-richer, gene-rich DNA.
  * CpG dinucleotide frequency (mean pooled) -- proximal enhancers lie near CpG-island promoters
    and active regulatory DNA keeps more CpGs than bulk (CpG-depleted) genome.
  * Presence (max pooled) of consensus binding sites of common enhancer-binding TFs.
  * Negative evidence: Alu SINE body (GC-rich but rarely a mappable DHS/cCRE) and (CA)n repeats.
"""
import numpy as np

L = 400
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_filter(cons, mismatches=0, pool="max"):
    """+1 for consensus base(s), -1 otherwise; N positions are 0.
    Output 1 for an exact match, decreasing linearly to 0 at (mismatches+1) mismatches."""
    w = np.zeros((len(cons), 4))
    n_inf = 0
    for j, c in enumerate(cons):
        ok = IUPAC[c]
        if len(ok) == 4:
            continue
        n_inf += 1
        for b in "ACGT":
            w[j, IDX[b]] = 1.0 if b in ok else -1.0
    # each mismatch costs 2; zero reached at (mismatches+1) mismatches -> 2*(mm+1) below the max
    span = 2.0 * (mismatches + 0.5)
    bias = -(n_inf - span)
    w = w / span
    bias = bias / span
    return {"weight": w, "bias": float(bias), "pool": pool, "start": 0, "end": L - len(cons) + 1}


def comp_filter(rows, bias, pool="mean"):
    w = np.array(rows, dtype=float)
    return {"weight": w, "bias": float(bias), "pool": pool, "start": 0, "end": L - len(w) + 1}


# (name, consensus, allowed mismatches, weight per strand-hit)
MOTIFS = [
    ("AP1", "TGASTCA", 0, 0.35),
    ("CRE", "TGACGTCA", 0, 0.30),
    ("ETS", "CCGGAAGT", 0, 0.35),
    ("SP_KLF", "GGGGCGGGG", 0, 0.30),
    ("CTCF", "CCGCGNGGNGGCAG", 1, 0.40),
    ("NRF1", "GCGCAYGCGC", 0, 0.30),
    ("NFY", "RRCCAATSR", 0, 0.20),
    ("CEBP", "TTGCGCAA", 0, 0.30),
    ("RUNX", "TGTGGTT", 0, 0.15),
    ("FOX", "TGTTTAC", 0, 0.10),
    ("GATA", "AGATAAG", 0, 0.15),
    ("TEAD", "CATTCCA", 0, 0.15),
    ("EBOX", "CACGTG", 0, 0.20),
    ("NFKB", "GGGRNTTTCC", 0, 0.25),
    ("YY1", "AAGATGGCGGC", 1, 0.25),
    # extra lineage / ubiquitous enhancer TFs
    ("NR_DR1", "AGGTCAAAGGTCA", 2, 0.25),   # HNF4/RXR/PPAR
    ("HNF1", "GTTAATNATTAAC", 2, 0.25),
    ("MEF2", "CTAWWWWTAG", 0, 0.20),
    ("OCT", "ATGCAAAT", 0, 0.15),
    ("IRF", "GAAASTGAAA", 0, 0.25),
    ("STAT", "TTCCNGGAA", 0, 0.20),
    ("RFX", "GTTGCCATGGCAAC", 2, 0.30),
    ("P53", "RRRCATGYYYRRRCATGYYY", 4, 0.30),
    ("KLF", "GGGTGKGGC", 0, 0.15),
    ("ETS2", "ACAGGAAGT", 0, 0.20),
    ("CTCF2", "CCASYAGRKGGCRS", 1, 0.30),
    ("ZNF143", "TTCCCAGAATGCATTG", 2, 0.25),
    ("BHLH", "CAGCTG", 0, 0.10),
    ("GRHL", "AACCGGTT", 0, 0.20),
    ("AP2", "GCCNNNGGC", 0, 0.10),
]

# Negative evidence: Alu left/right-arm segments that survive in old Alus.
REPEATS = [
    ("ALU_A", "TGTAATCCCAGCACTTTGGGAGG", 4, -0.6),
    ("ALU_B", "GCCTGTAGTCCCAGCTACTCGGGAGG", 4, -0.6),
    ("CA_REP", "CACACACACACACACA", 1, -0.4),
]

MOTIF_SCALE = 2.5
CENTER_FRAC = 0.6  # share of GC/CpG weight on the central 200 bp (0.5 = uniform over the window)
W_GC = 8.0
W_CPG = 15.0
W_CORE = 1.0
BIAS = -8.0 * 0.45 - 15.0 * 0.012 + 0.4 - 1.0 * 0.3


def build(features, classes):
    filters, v = [], []
    # GC fraction: whole window + extra weight on the central 200 bp
    filters.append(comp_filter([[0, 1, 1, 0]], 0.0))
    v.append(W_GC * (1 - CENTER_FRAC))
    f = comp_filter([[0, 1, 1, 0]], 0.0)
    f["start"], f["end"] = 100, 300
    filters.append(f)
    v.append(W_GC * CENTER_FRAC)
    # CpG frequency: same split
    filters.append(comp_filter([[0, 1, 0, 0], [0, 0, 1, 0]], -1.0))
    v.append(W_CPG * (1 - CENTER_FRAC))
    f = comp_filter([[0, 1, 0, 0], [0, 0, 1, 0]], -1.0)
    f["start"], f["end"] = 100, 300
    filters.append(f)
    v.append(W_CPG * CENTER_FRAC)
    # GC-rich core: max over the window of the GC excess of a 30-bp stretch above 60% GC
    # (the nucleosome-depleted, TF-bound core of an enhancer is usually its GC peak)
    if W_CORE:
        f = comp_filter([[0, 1, 1, 0]] * 30, -18.0, pool="max")
        f["weight"] = f["weight"] / 12.0
        f["bias"] = -18.0 / 12.0
        filters.append(f)
        v.append(W_CORE)
    for _, cons, mm, wt in MOTIFS + REPEATS:
        rc = revcomp(cons)
        strands = [cons] if rc == cons else [cons, rc]
        for s in strands:
            filters.append(motif_filter(s, mm))
            v.append(wt * MOTIF_SCALE)
    v = np.array(v)
    V = np.zeros((2, len(filters)))
    V[1] = v
    b = np.array([0.0, BIAS])
    pos = classes.index("enhancer") if "enhancer" in classes else 1
    if pos != 1:
        V = V[::-1].copy()
        b = b[::-1].copy()
    return {"filters": filters, "V": V, "b": b}
