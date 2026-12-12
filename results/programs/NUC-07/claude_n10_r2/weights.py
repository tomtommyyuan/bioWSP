import numpy as np

A, C, G, T = 0, 1, 2, 3
L = 1000
GC_COEF = 4.0
ALU_COEF = -0.25
PAIR_COEF = 80.0


def _onehot_motif(seq, match=1.0, mismatch=0.0):
    """Weight matrix for a consensus string (IUPAC subset); bias set so exact match -> 1."""
    iupac = {"A": "A", "C": "C", "G": "G", "T": "T", "S": "CG", "W": "AT",
             "R": "AG", "Y": "CT", "N": "ACGT", "K": "GT", "M": "AC"}
    w = np.zeros((len(seq), 4))
    n_spec = 0
    for j, ch in enumerate(seq):
        allowed = iupac[ch]
        if ch == "N":
            continue
        n_spec += 1
        for b in "ACGT":
            w[j, "ACGT".index(b)] = match if b in allowed else mismatch
    return w, n_spec


def _filter(weight, bias, pool, start=0, end=None):
    w = weight.shape[0]
    if end is None:
        end = L - w + 1
    return {"weight": np.asarray(weight, float), "bias": float(bias), "pool": pool,
            "start": int(start), "end": int(end)}


def build(features, classes):
    filters = []
    coefs = []

    # 1. CpG dinucleotide frequency over the whole window (CpG islands = promoters = H3K4me3)
    w = np.zeros((2, 4)); w[0, C] = 1; w[1, G] = 1
    filters.append(_filter(w, -1.0, "mean")); coefs.append(60.0)

    # 2. CpG frequency in the central 400 bp (peak usually near the centre)
    filters.append(_filter(w, -1.0, "mean", 300, 700)); coefs.append(30.0)

    # 3. GC content over the window
    w = np.zeros((1, 4)); w[0, C] = 1; w[0, G] = 1
    filters.append(_filter(w, 0.0, "mean")); coefs.append(GC_COEF)

    # 3b. CpG pairs at spacing k (k = 2..30): mean ~ (local CpG density)^2, rewards CpG clusters
    for k in range(2, 31):
        w = np.zeros((k + 2, 4)); w[0, C] = 1; w[1, G] = 1; w[k, C] = 1; w[k + 1, G] = 1
        filters.append(_filter(w, -3.0, "mean")); coefs.append(PAIR_COEF)

    # 4. local GC-rich stretch (CpG-island core), max over window
    w = np.zeros((24, 4)); w[:, C] = 1; w[:, G] = 1
    filters.append(_filter(w, -19.0, "max")); coefs.append(0.15)

    # 5+. promoter motifs (both strands), max pooled: 1 on exact match
    motifs = [
        ("GGGCGG", 0.3), ("CCGCCC", 0.3),           # SP/KLF GC box
        ("GCGCATGCGC", 0.5),                        # NRF1 (palindrome)
        ("CCGGAAGT", 0.4), ("ACTTCCGG", 0.4),       # ETS (GABPA/ELK)
        ("TGACGTCA", 0.4),                          # CREB/ATF (palindrome)
        ("GCCGCCATCTT", 0.4), ("AAGATGGCGGC", 0.4), # YY1
        ("CCAATCA", 0.15), ("TGATTGG", 0.15),       # NF-Y
    ]
    for m, c in motifs:
        w, n = _onehot_motif(m)
        filters.append(_filter(w, -(n - 1), "max")); coefs.append(c)

    # Alu repeats: GC/CpG-rich but mostly unmarked -> penalise. Segments of the Alu consensus,
    # both strands; score = matches - (n - 3), so up to 2 mismatches still fire (diverged copies).
    alu = [
        "GGCCGGGCGCGGTGGCTCACGCCTGT",   # 5' Alu left arm
        "TGTAATCCCAGCACTTTGGGAGGC",     # left arm, conserved
        "GAGGCGGGCGGATCACGAGGTCAGGAG",  # left arm
        "AAAATACAAAAATTAGCCGGGCGTGGTG", # right arm
    ]
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    for seg in alu:
        rc = "".join(comp[c] for c in reversed(seg))
        for m in (seg, rc):
            w, n = _onehot_motif(m)
            filters.append(_filter(w, -(n - 3), "max")); coefs.append(ALU_COEF)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # centre: CpG ~0.03 combined, GC ~0.5
    b = np.array([0.0, -(60 * 0.025 + 30 * 0.025 + GC_COEF * 0.5) - 0.8 - PAIR_COEF * 0.02 + 3.6])
    if list(classes) != ["no_H3K4me3", "H3K4me3"]:
        idx = list(classes).index("H3K4me3")
        if idx == 0:
            V = V[::-1].copy(); b = b[::-1].copy()
    return {"filters": filters, "V": V, "b": b}
