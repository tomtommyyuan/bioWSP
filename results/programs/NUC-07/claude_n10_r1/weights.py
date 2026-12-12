import numpy as np

# Hand-set model for H3K4me3 (K562). H3K4me3 sits on active promoters, which in
# human are mostly CpG-island promoters: CpG-dense, GC-rich, and enriched in a
# handful of promoter TF motifs (Sp1 GC-box, NRF1, ETS/GABPA, NFY CCAAT, CREB,
# YY1, ZNF143). The model scores CpG density, GC content, local GC peaks and
# motif counts, all as handcrafted linear evidence.

L = 1000
GC_COEF = 4.0
CENTER_COEF = 0.0
GCPEAK_COEF = 0.0
MOTIF_SCALE = 0.0   # promoter motifs tested on dev: no gain over CpG + GC, so off
BASES = "ACGT"
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "N": "ACGT",
    "S": "CG", "W": "AT", "R": "AG", "Y": "CT", "K": "GT", "M": "AC",
}


def revcomp(s):
    rc = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N", "S": "S", "W": "W",
          "R": "Y", "Y": "R", "K": "M", "M": "K"}
    return "".join(rc[c] for c in reversed(s))


def motif_filter(consensus, mismatches=1):
    """+1 for each matching specified base; fires (value >= 1) when at most
    `mismatches` specified positions disagree."""
    w = np.zeros((len(consensus), 4))
    nspec = 0
    for j, c in enumerate(consensus):
        allowed = IUPAC[c]
        if len(allowed) == 4:
            continue
        nspec += 1
        for b in allowed:
            w[j, BASES.index(b)] = 1.0
    bias = -(nspec - mismatches - 1)
    return w, float(bias)


def full(w, bias, pool="mean"):
    width = w.shape[0]
    return {"weight": w, "bias": bias, "pool": pool, "start": 0, "end": L - width + 1}


def build(features, classes):
    filters = []
    coefs = []

    # 1. CpG dinucleotide counter: fires 1 at each CG. Mean pool -> CpG fraction.
    w = np.zeros((2, 4)); w[0, 1] = 1; w[1, 2] = 1
    filters.append(full(w, -1.0)); coefs.append(100.0)

    # 2. GC content: mean pool -> GC fraction.
    w = np.zeros((1, 4)); w[0, 1] = 1; w[0, 2] = 1
    filters.append(full(w, 0.0)); coefs.append(GC_COEF)

    # 2b. Extra weight on CpGs in the central 500 bp (in case windows are peak-centred).
    if CENTER_COEF:
        w = np.zeros((2, 4)); w[0, 1] = 1; w[1, 2] = 1
        filters.append({"weight": w, "bias": -1.0, "pool": "mean", "start": 250, "end": 750})
        coefs.append(CENTER_COEF)

    # 3. Local GC peak: GC count in a 24-bp sliding window, above 16/24; max pool.
    if GCPEAK_COEF:
        w = np.zeros((24, 4)); w[:, 1] = 1; w[:, 2] = 1
        filters.append({"weight": w, "bias": -16.0, "pool": "max", "start": 0, "end": L - 24 + 1})
        coefs.append(GCPEAK_COEF)

    # 4. Promoter motifs, both strands, mean-pooled counts. An exact site adds `c`.
    motifs = [] if not MOTIF_SCALE else [
        ("GGGGCGGGG", 1, 0.25),     # Sp1/KLF GC-box
        ("GCGCATGCGC", 1, 0.4),     # NRF1 (palindromic)
        ("CCGGAAGT", 0, 0.3),       # ETS / GABPA
        ("CCAATCA", 0, 0.2),        # NFY CCAAT box
        ("TGACGTCA", 1, 0.3),       # CREB/ATF CRE (palindromic)
        ("AAGATGGCGG", 1, 0.3),     # YY1
        ("TTCCCAGAATGC", 2, 0.3),   # ZNF143 SBS
        ("CACGTG", 0, 0.1),         # E-box (MYC/MAX/USF)
    ]
    for cons, mm, c in motifs:
        seen = set()
        for s in (cons, revcomp(cons)):
            if s in seen:
                continue
            seen.add(s)
            w, bb = motif_filter(s, mm)
            filters.append(full(w, bb)); coefs.append(MOTIF_SCALE * c * 1000.0 / (mm + 1))

    pos = 1 if classes[1] == "H3K4me3" else 0
    K = len(filters)
    V = np.zeros((2, K))
    V[pos] = np.array(coefs) / 2
    V[1 - pos] = -np.array(coefs) / 2
    # threshold: CpG ~2% and GC ~45%
    thr = (100.0 + CENTER_COEF) * 0.016 + GC_COEF * 0.45
    b = np.zeros(2)
    b[pos] = -thr / 2
    b[1 - pos] = thr / 2
    return {"filters": filters, "V": V, "b": b}
