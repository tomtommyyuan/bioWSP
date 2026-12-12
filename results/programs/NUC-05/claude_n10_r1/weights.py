import numpy as np

BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

L = 300


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_filter(motif, mismatches=1, start=0, end=None, pool="max"):
    """Match score: +1 per specified position matched, -1 for a clear mismatch.
    Output = relu(score - (n_spec - mismatches - 1)) / (mismatches + 1), so a perfect
    match gives 1 and each mismatch lowers it (a mismatch costs 2 points)."""
    w = len(motif)
    W = np.zeros((w, 4))
    n_spec = 0
    for j, ch in enumerate(motif):
        allowed = IUPAC[ch]
        if len(allowed) == 4:
            continue
        n_spec += 1
        for c, b in enumerate(BASES):
            W[j, c] = 1.0 if b in allowed else -1.0
    # perfect score = n_spec; each mismatch costs 2
    thr = n_spec - 2 * mismatches - 1
    scale = 1.0 / (n_spec - thr)
    W = W * scale
    bias = -thr * scale
    if end is None:
        end = L - w + 1
    return {"weight": W, "bias": float(bias), "pool": pool, "start": int(start), "end": int(end)}


def dinuc_filter(d1, d2, pool="mean", start=0, end=None):
    W = np.zeros((2, 4))
    W[0, BASES.index(d1)] = 1.0
    W[1, BASES.index(d2)] = 1.0
    if end is None:
        end = L - 1
    return {"weight": W, "bias": -1.0, "pool": pool, "start": start, "end": end}


def gc_window_filter(w, thr, pool="mean"):
    W = np.zeros((w, 4))
    W[:, 1] = 1.0
    W[:, 2] = 1.0
    return {"weight": W / w, "bias": -thr / w, "pool": pool, "start": 0, "end": L - w + 1}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # --- composition: CpG islands (most TATA-less promoters are CpG-island promoters)
    add(dinuc_filter("C", "G"), 40.0)                        # CpG fraction, whole window
    add(dinuc_filter("C", "G", start=0, end=120), 20.0)      # CpG fraction around the TSS
    gc = {"weight": np.array([[0, 1, 1, 0]], float), "bias": 0.0, "pool": "mean",
          "start": 0, "end": L}
    add(gc, 6.0)                                             # GC fraction
    add(gc_window_filter(32, 20.0), 1.5)                     # excess of GC-rich 32-bp stretches
    gc_core = dict(gc, start=0, end=110)
    add(gc_core, 3.0)                                      # GC fraction around the TSS
    # TpG/CpA are elevated where CpG were lost by methylation (non-island DNA): mild negative
    add(dinuc_filter("T", "G"), -3.0)
    add(dinuc_filter("C", "A"), -3.0)

    # --- promoter motifs (both strands), max pooled over window
    motifs = [
        ("GGGGCGGGG", 1, 0.5),     # Sp1 GC box
        ("GCGCATGCGC", 1, 0.6),    # NRF1
        ("CCGGAAGT", 1, 0.4),      # ETS / GABPA
        ("RRCCAATSRG", 1, 0.3),    # NF-Y CCAAT box
        ("TGACGTCA", 1, 0.5),      # CREB
        ("AAGATGGCGGC", 1, 0.4),   # YY1
        ("CACGTG", 0, 0.2),        # E-box (USF/MYC)
        ("TCTCGCGAGA", 1, 0.4),    # "M8" palindrome (ZBTB33 / BANP)
        ("TTCCCAGAATGC", 1, 0.4),  # ZNF143 SBS
        ("ACTACAATTCCC", 1, 0.4),  # THAP11/ZNF143 ACTACA motif
    ]
    for m, mm, c in motifs:
        add(motif_filter(m, mm), c)
        rc = revcomp(m)
        if rc != m:
            add(motif_filter(rc, mm), c)

    # --- Alu repeats: GC/CpG-rich but not promoters -> negative evidence
    for m in ["TGTAATCCCAGCA", "GGAGGCTGAGG", "GCCTGTAATCC"]:
        add(motif_filter(m, 1), -0.8)
        add(motif_filter(revcomp(m), 1), -0.8)

    # --- number of GC boxes (promoters often carry several Sp/KLF sites)
    for m in ["GGGCGG", "CCGCCC"]:
        add(motif_filter(m, 0, pool="mean"), 0.15 * (L - len(m) + 1))

    # --- Initiator at the annotated TSS: plus strand TSS at 49, minus strand TSS at 10
    add(motif_filter("YYANWYY", 0, start=44, end=52), 0.3)
    add(motif_filter("RRWNTRR", 0, start=3, end=10), 0.3)

    K = len(filters)
    assert K <= 64
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # offset: approximate midpoint between expected class means
    b = np.array([0.0, -5.3])
    return {"filters": filters, "V": V, "b": b}
