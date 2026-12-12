"""Hand-written promoter detector (no training).

Window = 300 bp, oriented in the direction of transcription, TSS near position 50
(so the window spans roughly -50 .. +250 relative to the TSS).

Each filter is a relu unit; every feature's contribution to the score is a
hand-chosen number in rough "log-odds" units.  See FINAL.md.
"""
import numpy as np

L = 300
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "W": "AT", "S": "CG", "R": "AG", "Y": "CT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "W": "W", "S": "S", "R": "Y", "Y": "R",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_weight(s):
    """1 for every allowed base at every position (N positions contribute 0)."""
    w = np.zeros((len(s), 4))
    for j, ch in enumerate(s):
        if ch == "N":
            continue
        for b in IUPAC[ch]:
            w[j, IDX[b]] = 1.0
    return w


def n_informative(s):
    return sum(1 for ch in s if ch != "N")


def motif_filter(s, mismatches_allowed, pool="max", start=0, end=None):
    """Fires with value (allowed + 0.5 - mismatches)/(allowed + 0.5): 1 for a perfect
    match, falling linearly, 0 beyond `mismatches_allowed` mismatches."""
    w = motif_weight(s)
    k = n_informative(s)
    scale = 1.0 / (mismatches_allowed + 0.5)
    bias = -(k - mismatches_allowed - 0.5)
    if end is None:
        end = L - len(s) + 1
    return {"weight": w * scale, "bias": float(bias * scale), "pool": pool,
            "start": int(start), "end": int(min(end, L - len(s) + 1))}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(float(c))

    # ---- composition -------------------------------------------------------
    # CpG dinucleotide indicator (1 exactly at a CG step), mean-pooled.
    cg = np.zeros((2, 4)); cg[0, IDX["C"]] = 1; cg[1, IDX["G"]] = 1
    n_all = L - 1
    # +0.2 per CpG anywhere in the window
    add({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": n_all}, 0.20 * n_all)
    # extra +0.1 per CpG in the core promoter / first exon (-50 .. +100)
    add({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": 150}, 0.10 * 150)

    # G and C fractions over the window: GC content (+6 per unit GC fraction)
    g1 = np.zeros((1, 4)); g1[0, IDX["G"]] = 1
    c1 = np.zeros((1, 4)); c1[0, IDX["C"]] = 1
    add({"weight": g1, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, 6.0)
    add({"weight": c1, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, 6.0)
    # Transcription-coupled G>C skew on the sense strand downstream of the TSS
    # (positives are oriented, negatives are not).
    add({"weight": g1, "bias": 0.0, "pool": "mean", "start": 70, "end": L}, 5.0)
    add({"weight": c1, "bias": 0.0, "pool": "mean", "start": 70, "end": L}, -5.0)

    # ---- positional core-promoter elements ----------------------------------
    # TATA box ~ -31..-24  => motif start ~ 15..30
    add(motif_filter("TATAWAWR", 1, start=12, end=34), 1.5)
    # Initiator BBCA(+1)BW, A at ~position 50 => motif start ~47
    add(motif_filter("BBCABW", 1, start=40, end=56), 0.6)
    # Downstream promoter element RGWYV at +28..+32 (weak)
    add(motif_filter("RGWYV", 0, start=74, end=86), 0.2)

    # ---- common promoter TF sites (both strands) ---------------------------
    for s, mm, c, lo, hi in [
        ("GGGGCGGGG", 1, 0.5, 0, 160),      # Sp1 GC box
        ("CCGGAAGT", 1, 0.5, 0, 160),       # ETS (GABPA/ELK)
        ("GCGCATGCGC", 1, 0.6, 0, 200),     # NRF1 (palindrome)
        ("TGACGTCA", 1, 0.6, 0, 160),       # CRE (palindrome)
        ("RRCCAATSR", 1, 0.4, 0, 120),      # NF-Y CCAAT box
        ("AAGATGGCGGC", 1, 0.5, 30, 140),   # YY1 (often just downstream of TSS)
        ("TCTCGCGAGA", 1, 0.5, 0, 160),     # ZBED1/"M8" palindrome
    ]:
        add(motif_filter(s, mm, start=lo, end=hi), c)
        rc = revcomp(s)
        if rc != s:
            add(motif_filter(rc, mm, start=lo, end=hi), c)

    # Count of GC boxes (GGGCGG) across the window, both strands: +0.15 each
    for s in ("GGGCGG", "CCGCCC"):
        f = motif_filter(s, 0, pool="mean")
        n = f["end"] - f["start"]
        add(f, 0.15 * n)   # a perfect match outputs 1

    # ---- negatives: Alu repeats (GC/CpG-rich but not promoters) ------------
    # Conserved Alu segments, both strands; fire at >= ~75 % identity.
    for s in ("CTCACGCCTGTAATCCCAGCACTTTGGGAGGC",
              "TGCAGTGAGCCGAGATCGCGCCACTGCACTCC",
              "GAGGCTGAGGCAGGAGAATCGCTTGAACCCGG"):
        for seq in (s, revcomp(s)):
            add(motif_filter(seq, 8), -3.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # Centre: a typical non-promoter (GC 0.41, ~3 CpG) scores ~3.2, a CpG-poor
    # promoter ~4.9, a CpG-island promoter >10.
    b = np.array([0.0, -4.3])
    return {"filters": filters, "V": V, "b": b}
