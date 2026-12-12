import numpy as np

# Column order A, C, G, T
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
L = 300


def motif(consensus, mismatch=-1.0, allowed_mismatch=0.0):
    """Filter that gives (matches - mismatches) for the consensus; bias set so that
    a perfect match gives 1 + allowed_mismatch*(1-mismatch) ... i.e. output = 1 at perfect match
    when allowed_mismatch = 0; each mismatch removes (1 - mismatch)."""
    w = len(consensus)
    F = np.full((w, 4), mismatch, dtype=float)
    n_spec = 0
    for j, ch in enumerate(consensus):
        if ch == "N":
            F[j, :] = 0.0
            continue
        n_spec += 1
        for b in IUPAC[ch]:
            F[j, IDX[b]] = 1.0
    # perfect match score = n_spec; fire = score - n_spec + 1 + allowed*(1-mismatch)
    bias = -(n_spec - 1.0) + allowed_mismatch * (1.0 - mismatch)
    return F, bias


def revcomp(s):
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
            "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}
    return "".join(comp[c] for c in reversed(s))


def filt(F, bias, pool, start, end):
    w = F.shape[0]
    start = max(0, int(start))
    end = min(int(end), L + 1 - w)
    return {"weight": np.asarray(F, dtype=float), "bias": float(bias),
            "pool": pool, "start": start, "end": end}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # 1) CpG-island first-order Markov log-odds (Durbin et al., Biological Sequence Analysis,
    #    "+" CpG-island vs "-" non-island transition tables; log2 ratios, rows=from, cols=to, ACGT).
    #    One width-2 filter per dinucleotide, mean-pooled = dinucleotide frequency; V holds the
    #    log-odds scaled down (the 299 transitions are far from independent evidence).
    beta = np.array([[-0.740, 0.419, 0.580, -0.803],
                     [-0.913, 0.302, 1.812, -0.685],
                     [-0.624, 0.461, 0.331, -0.730],
                     [-1.169, 0.573, 0.393, -0.679]])
    s_markov = 0.025 * 299
    for i, x1 in enumerate("ACGT"):
        for j, x2 in enumerate("ACGT"):
            F, b = motif(x1 + x2)
            add(filt(F, b, "mean", 0, L), s_markov * beta[i, j])
    # CpG density concentrated around TSS (position ~50): extra emphasis on 0..150
    F, b = motif("CG")
    add(filt(F, b, "mean", 0, 150), 15.0)

    M = 1.0  # overall weight of sequence-motif evidence relative to composition

    # 3) TATA box ~ -30 (positions ~15..35). Exact TATAWAWR only: one-mismatch hits are
    #    common by chance in AT-rich background, an exact hit near -30 is not.
    F, b = motif("TATAWAWR")
    add(filt(F, b, "max", 10, 40), 1.5 * M)

    # 4) Initiator YYANWYY with A at TSS (~50); DPE RGWYV at ~+28..+32
    F, b = motif("YYANWYY")
    add(filt(F, b, "max", 40, 56), 0.3 * M)
    F, b = motif("RGWYV")
    add(filt(F, b, "max", 74, 84), 0.1 * M)
    # BREu SSRCGCC just upstream of TATA (~ -38)
    F, b = motif("SSRCGCC")
    add(filt(F, b, "max", 5, 25), 0.2 * M)

    # 5) Sp1 GC box GGGCGG / CCGCCC
    for cons in ("GGGCGG", "CCGCCC"):
        F, b = motif(cons)
        add(filt(F, b, "max", 0, L), 0.3 * M)

    # 6) Promoter-enriched TF sites (palindromes listed once, others both strands):
    #    NRF1, ETS (GABPA/ELK), CREB/ATF, CCAAT (NF-Y), ZBED1/"M8" TCTCGCGAGA, E-box,
    #    YY1 AANATGGCG, ZNF143 CCCAGAATG.
    for cons, c, both in (("GCGCAYGCGC", 0.4, False), ("CCGGAAGY", 0.3, True),
                          ("TGACGTCA", 0.3, False), ("CCAAT", 0.1, True),
                          ("TCTCGCGAGA", 0.5, False), ("CACGTG", 0.2, False),
                          ("AANATGGCG", 0.3, True), ("CCCAGAATG", 0.3, True)):
        for c2 in ((cons, revcomp(cons)) if both else (cons,)):
            F, b = motif(c2, allowed_mismatch=0.0)
            add(filt(F, b, "max", 0, L), c * M)

    # 7) Alu repeats: GC/CpG-rich but not promoters (common in random genomic windows).
    #    Characteristic Alu substrings, both strands, tolerant to 2 mismatches.
    alu = ("TGTAATCCCAGC", "GGCTCACGCC", "GAGGCGGGCGGATC", "CACTTTGGGAGGC",
           "ACGGTGAAACCCCG", "CTACTAAAAATACA", "TGTAGTCCCAGCTA", "GTGAGCCGAGATCG",
           "CACTGCACTCCAGC")
    for cons in alu:
        for c2 in (cons, revcomp(cons)):
            F, b = motif(c2, allowed_mismatch=2.0)
            add(filt(F, b, "max", 0, L), -0.3)

    # 8) Transcribed-strand GC skew downstream of the TSS: G over C on the coding strand
    #    (T/A skew is documented in introns but not reliably in 5'UTR/first exon; omitted.)
    SK = 4.0
    add(filt(np.array([[0.0, 0.0, 1.0, 0.0]]), 0.0, "mean", 60, L), SK)
    add(filt(np.array([[0.0, 1.0, 0.0, 0.0]]), 0.0, "mean", 60, L), -SK)

    K = len(filters)
    s = np.array(coefs, dtype=float)
    # score = s . p - offset.  Markov log-odds is centred at 0; CpG near TSS ~0.04 midpoint; small motif baseline.
    offset = 15.0 * 0.04 + 0.3 * M - 1.5
    V = np.zeros((2, K))
    V[1] = s / 2.0
    V[0] = -s / 2.0
    b = np.array([offset / 2.0, -offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
