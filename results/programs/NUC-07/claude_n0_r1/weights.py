import numpy as np

# Column order A, C, G, T
_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC", "N": "ACGT",
}
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
         "W": "W", "K": "M", "M": "K", "N": "N"}

L = 1000


def _rc(s):
    return "".join(_COMP[c] for c in reversed(s))


def _motif_filter(seq, mismatches=1):
    """Match filter: +1 for allowed base at specific positions, -1 for others;
    degenerate 2-base positions get +0.5/-0.5; N gets 0.
    Bias set so a perfect match gives `mismatches`+1 and one with `mismatches`
    specific-position mismatches gives ~0 ... scaled so a perfect match = 1."""
    w = np.zeros((len(seq), 4))
    total = 0.0
    for j, ch in enumerate(seq):
        allowed = _IUPAC[ch]
        if len(allowed) == 4:
            continue
        val = 1.0 if len(allowed) == 1 else 0.5
        for b in "ACGT":
            w[j, _IDX[b]] = val if b in allowed else -val
        total += val
    # perfect score = total; each specific mismatch costs 2
    bias = -(total - 2.0 * mismatches - 1.0)  # perfect -> 2*mm+1; mm mismatches -> 1
    scale = 1.0 / (2.0 * mismatches + 1.0)
    return w * scale, bias * scale


def _dinuc_filter(a, b):
    w = np.zeros((2, 4))
    w[0, _IDX[a]] = 1.0
    w[1, _IDX[b]] = 1.0
    return w, -1.0


def build(features, classes):
    filters = []
    weights = []  # score contribution per filter (positive -> H3K4me3)

    # 1. CpG dinucleotide density over the whole window. H3K4me3 in K562 sits on
    #    active promoters, which are overwhelmingly CpG islands (CpG ~0.05-0.1/bp
    #    vs ~0.01/bp in bulk genome). This is the dominant feature.
    w, b = _dinuc_filter("C", "G")
    filters.append(dict(weight=w, bias=b, pool="mean", start=0, end=L - 1))
    weights.append(50.0)
    # 1b. Extra weight on CpG density in the central 500 bp (peak usually near
    #     the window centre).
    filters.append(dict(weight=w.copy(), bias=b, pool="mean", start=250, end=750))
    weights.append(25.0)

    # 2. G+C content (mean). CGI promoters are GC-rich (~0.6-0.7) vs 0.41 genome.
    w = np.zeros((1, 4)); w[0, 1] = 1.0; w[0, 2] = 1.0
    filters.append(dict(weight=w, bias=0.0, pool="mean", start=0, end=L))
    weights.append(4.0)

    # 3. Local CpG-island-like GC richness: 24-bp window with S=+1, W=-1;
    #    max-pooled; fires when a run is >=~ 21/24 GC.
    w = np.zeros((24, 4)); w[:, 1] = 1.0; w[:, 2] = 1.0; w[:, 0] = -1.0; w[:, 3] = -1.0
    filters.append(dict(weight=w / 6.0, bias=-18.0 / 6.0, pool="max", start=0, end=L - 23))
    weights.append(0.5)

    # 4. Promoter TF motifs (both strands), max-pooled presence.
    motifs = [
        ("GGGGCGGGG", 1, 0.35),     # SP1/KLF GC-box
        ("GCGCAYGCGC", 1, 0.5),     # NRF1 (palindromic)
        ("CCGGAAGT", 0, 0.4),       # ETS (GABPA/ELK1)
        ("RRCCAATSR", 0, 0.3),      # NF-Y CCAAT box
        ("TGACGTCA", 1, 0.35),      # CREB/ATF (palindromic)
        ("AAGATGGCGGC", 1, 0.4),    # YY1
        ("ACTACAATTCCC", 2, 0.4),   # ZNF143/THAP11 SBS
        ("CACGTG", 0, 0.15),        # E-box (MYC/MAX/USF)
    ]
    for seq, mm, wt in motifs:
        seqs = [seq] if _rc(seq) == seq else [seq, _rc(seq)]
        for s in seqs:
            fw, fb = _motif_filter(s, mm)
            filters.append(dict(weight=fw, bias=float(fb), pool="max",
                                start=0, end=L - len(s) + 1))
            weights.append(wt)

    # 5. Negative: long A or T homopolymer runs / AT-rich stretches typical of
    #    L1/intergenic DNA (poly-A tails), mean-pooled AT-richness in 16bp.
    w = np.zeros((16, 4)); w[:, 0] = 1.0; w[:, 3] = 1.0; w[:, 1] = -1.0; w[:, 2] = -1.0
    filters.append(dict(weight=w / 4.0, bias=-12.0 / 4.0, pool="mean", start=0, end=L - 15))
    weights.append(-3.0)

    K = len(filters)
    for f in filters:
        f["weight"] = np.asarray(f["weight"], dtype=float)
        f["bias"] = float(f["bias"])
    wv = np.array(weights, dtype=float)
    V = np.zeros((2, K))
    V[1] = wv / 2.0
    V[0] = -wv / 2.0
    # Threshold: CpG ~0.025/bp, GC ~0.52 at the decision boundary.
    offset = 50.0 * 0.025 + 25.0 * 0.025 + 4.0 * 0.52 + 0.3
    b = np.array([offset / 2.0, -offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
