import numpy as np

# Hand-set enhancer detector.  Every number below is a prior, not a fitted value.
#
# Features (all pooled per filter, then a linear read-out; V[0] = 0 so that
# score = V[1] @ p + b[1] - b[0]):
#   1. G+C fraction (whole window, and the central 200 bp)       -> enhancers are GC-rich
#   2. CpG dinucleotide frequency (whole window, central 200 bp) -> CpG-rich regulatory DNA
#   3. Presence of common enhancer TF motifs (AP-1, CRE, ETS, CTCF, SP/KLF, NRF1,
#      E-box, NF-Y, CEBP, FOX, RUNX, TEAD, HNF4, HNF1, GRE, NF-kB, MEF2, IRF, GATA)
#   4. Presence of Alu repeat fragments (negative evidence: GC-rich but rarely
#      annotated as enhancer-like elements; offsets their high GC score)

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


def motif_filter(seq, mismatches=0, pool="max", start=0, end=None):
    """+1 for an allowed base, -1 for a disallowed one, 0 at N.  Bias set so that a
    sequence with `mismatches` mismatches gives activation 1/(1+2m) ... perfect gives 1."""
    w = len(seq)
    F = np.zeros((w, 4))
    n_spec = 0
    for j, ch in enumerate(seq):
        allowed = IUPAC[ch]
        if len(allowed) == 4:
            continue
        n_spec += 1
        for b in "ACGT":
            F[j, IDX[b]] = 1.0 if b in allowed else -1.0
    # perfect match score = n_spec; each mismatch costs 2
    bias = -(n_spec - 2 * mismatches - 1)
    scale = 1.0 / (1 + 2 * mismatches)
    if end is None:
        end = L - w + 1
    return {"weight": F * scale, "bias": float(bias * scale), "pool": pool,
            "start": int(start), "end": int(end)}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # --- 1. GC content (w=1, mean pooling) ---
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, 7.0)
    add({"weight": gc, "bias": 0.0, "pool": "mean", "start": 100, "end": 300}, 5.0)

    # --- 2. CpG dinucleotides (w=2: C then G, fires 1 only on CG) ---
    cg = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    add({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": L - 1}, 35.0)
    add({"weight": cg, "bias": -1.0, "pool": "mean", "start": 100, "end": 299}, 25.0)

    # --- 3. TF motifs (max pooled presence), (consensus, mismatches, weight) ---
    motifs = [
        ("TGASTCA", 0, 0.6),            # AP-1 (palindromic as written)
        ("TGACGTCA", 0, 0.5),           # CREB/ATF
        ("CCGGAAGT", 0, 0.4),           # ETS
        ("CCASYAGRKGGCRS", 1, 0.6),     # CTCF core
        ("GGGGCGGGG", 0, 0.3),          # SP1
        ("GCCMCACCC", 0, 0.3),          # KLF
        ("GCGCATGCGC", 0, 0.4),         # NRF1
        ("CACGTG", 0, 0.3),             # E-box (MYC/USF/MAX)
        ("CAGCTG", 0, 0.15),            # E-box (bHLH)
        ("RRCCAATSR", 0, 0.3),          # NF-Y
        ("TTRCGCAAY", 0, 0.4),          # CEBP
        ("TGTTTAC", 0, 0.3),            # FOX
        ("TGTGGTTW", 0, 0.3),           # RUNX
        ("ACATTCCW", 0, 0.3),           # TEAD
        ("CAAAGKYCA", 0, 0.3),          # HNF4
        ("GTTAATNATTAAC", 1, 0.4),      # HNF1
        ("AGAACANNNTGTTCT", 1, 0.4),    # GR/AR/PR
        ("GGGRNTTYCC", 0, 0.3),         # NF-kB
        ("CTAWWWWTAG", 0, 0.3),         # MEF2
        ("GAAASNGAAA", 0, 0.2),         # IRF / ISRE
        ("WGATAR", 0, 0.1),             # GATA
    ]
    for seq, mm, wt in motifs:
        rc = revcomp(seq)
        add(motif_filter(seq, mm), wt)
        if rc != seq:
            add(motif_filter(rc, mm), wt)

    # --- 4. Alu fragments (CpG positions masked to N: old Alus lost them) ---
    alu = [
        "GGCTCANNCCTGTAATCCCAGCACTTTGGGAG",
        "GGAGGCTGAGGCAGGAGAATGGNGTGAACCCG",
        "GCTTGCAGTGAGCNGAGATNGNGCCACTGCAC",
    ]
    for seq in alu:
        add(motif_filter(seq, 6), -0.5)
        add(motif_filter(revcomp(seq), 6), -0.5)

    K = len(filters)
    assert K <= 64, K
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    b = np.array([0.0, -6.8])
    return {"filters": filters, "V": V, "b": b}
