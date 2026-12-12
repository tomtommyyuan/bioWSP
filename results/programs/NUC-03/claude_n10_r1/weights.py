import numpy as np

IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}


def rc(s):
    return "".join(COMP[c] for c in reversed(s))


def motif(cons, mismatch=-1.0):
    """PWM from an IUPAC consensus: +1 for an allowed base, `mismatch` otherwise; N columns are 0."""
    w = np.zeros((len(cons), 4))
    for j, ch in enumerate(cons):
        if ch == "N":
            continue
        allowed = IUPAC[ch]
        for b in "ACGT":
            w[j, IDX[b]] = 1.0 if b in allowed else mismatch
    return w


def nspec(cons):
    return sum(1 for ch in cons if ch != "N")


def fuzzy(cons, mism_allowed):
    """Fires (n - 2*mism_allowed - (score deficit)) ... : value = 1 + mism_allowed*2 - 2*mismatches, clipped at 0.
    Perfect match -> 1 + 2*m; each mismatch costs 2."""
    w = motif(cons, mismatch=-1.0)
    n = nspec(cons)
    return w, -(n - 1.0 - 2.0 * mism_allowed)


def exact(cons):
    """Fires (value 1) only on an exact match."""
    w = motif(cons, mismatch=-10.0)
    return w, -(nspec(cons) - 1.0)


TATA_COEF = 1.0
INR_COEF = 0.5
TF_SCALE = 1.5
GC_COEF = 24.0
DIAG = False   # diagnostic used once on dev: AUROC 0.525, i.e. TSS-at-50 placement > TSS-at-250


def build_diag():
    """Diagnostic: TATA+Inr placed for TSS at 50 minus the same placed for TSS at 250."""
    filters, coefs = [], []
    for off, sign in ((0, 1.0), (200, -1.0)):
        w, b = fuzzy("TATAWAWR", 1)
        filters.append({"weight": w, "bias": b, "pool": "max", "start": 12 + off, "end": 32 + off})
        coefs.append(sign)
        w, b = fuzzy("YYANWYY", 0)
        filters.append({"weight": w, "bias": b, "pool": "max", "start": 44 + off, "end": 52 + off})
        coefs.append(sign)
    V = np.zeros((2, len(filters)))
    V[1] = coefs
    return {"filters": filters, "V": V, "b": np.zeros(2)}


def build(features, classes):
    if DIAG:
        return build_diag()
    filters = []
    coefs = []
    offset = [0.0]

    def add(weight, bias, pool, start, end, coef, baseline=0.0):
        weight = np.asarray(weight, dtype=float)
        w = weight.shape[0]
        end = min(end, 301 - w)
        filters.append({"weight": weight, "bias": float(bias), "pool": pool,
                        "start": int(start), "end": int(end)})
        coefs.append(float(coef))
        offset[0] -= coef * baseline   # centre each feature on its expected background value

    # ---- composition (CpG islands) -------------------------------------------------------
    w, b = exact("CG")
    add(w, b, "mean", 0, 300, 120.0, baseline=0.03)          # CpG density, whole window
    add(w, b, "mean", 10, 110, 40.0, baseline=0.03)          # extra weight around the TSS (pos 50)
    # saturating CpG count: does each 30-bp segment contain at least one CpG?  (resolves the
    # low-CpG range, where non-CpG-island promoters still carry more CpGs than bulk DNA)
    # (tried on dev: hurt AUROC 0.9035 -> 0.8992, so disabled)
    for i in range(0):
        coef = 0.5 if i < 4 else 0.3
        add(w, b, "max", 30 * i, 30 * i + 30, coef, baseline=0.3)
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc, 0.0, "mean", 0, 300, GC_COEF, baseline=0.5)      # G+C content

    # ---- strand asymmetry downstream of the TSS (coding strand G>C, T>A) -----------------
    gskew = np.array([[0.0, -1.0, 1.0, 0.0]])
    add(gskew, 1.0, "mean", 55, 300, 6.0, baseline=1.0)      # 1 + f(G) - f(C)
    tskew = np.array([[-1.0, 0.0, 0.0, 1.0]])
    add(tskew, 1.0, "mean", 55, 300, 3.0, baseline=1.0)      # 1 + f(T) - f(A)

    # ---- core promoter elements at fixed positions (TSS ~ 50) ------------------------------
    w, b = fuzzy("TATAWAWR", 1)                               # TATA box at -31..-24
    add(w, b, "max", 12, 32, TATA_COEF)
    w, b = fuzzy("YYANWYY", 0)                                # Initiator spanning the TSS
    add(w, b, "max", 44, 52, INR_COEF)

    # (tried on dev together with G-skew 10: AUROC 0.9067 -> 0.9049, so disabled)
    #   long AT-rich stretch (>= 25 of 32 bp A/T), coef -0.3
    #   first-exon splice donor MAGGTRAGT (1 mismatch) at 60-300, coef 0.5

    # ---- promoter-associated TF sites (presence anywhere, mostly near TSS) ----------------
    for cons, m, coef, s, e in [
        ("GGGCGG", 0, 0.3, 0, 300), ("CCGCCC", 0, 0.3, 0, 300),     # Sp1 GC box
        ("GCGCATGCGC", 1, 0.5, 0, 300),                              # NRF1
        ("CCGGAAGT", 0, 0.4, 0, 300), ("ACTTCCGG", 0, 0.4, 0, 300),  # ETS/GABP
        ("TGACGTCA", 1, 0.3, 0, 300),                                # CRE
        ("CACGTG", 0, 0.2, 0, 300),                                  # E-box (USF/MYC)
        ("CCAAT", 0, 0.15, 0, 60), ("ATTGG", 0, 0.15, 0, 60),        # NF-Y CCAAT box (upstream)
        ("AAGATGGCGGC", 2, 0.4, 0, 300),                             # YY1
    ]:
        w, b = fuzzy(cons, m) if m else exact(cons)
        if m:
            w = w / (1.0 + 2.0 * m)   # perfect match -> value 1
            b = b / (1.0 + 2.0 * m)
        add(w, b, "max", s, e, coef * TF_SCALE)

    # ---- repeats typical of non-promoter genomic DNA --------------------------------------
    # Alu probes: CpG-free stretches of the AluS consensus (CpGs decay fastest in old copies),
    # allowing ~18% mismatches; both orientations.
    alu = ["TGTAATCCCAGCACTTTGGGAGG", "TCTCTACTAAAAATACAAAAAATTAG", "CCTGTAGTCCCAGCTACTC",
           "GGAGGCTGAGGCAGGAGAATGG", "CACTGCACTCCAGCCTGGG"]
    for s in alu:
        m = int(round(0.18 * len(s)))
        for cons in (s, rc(s)):
            w, b = fuzzy(cons, m)
            w = w / (1.0 + 2.0 * m)
            b = b / (1.0 + 2.0 * m)
            add(w, b, "max", 0, 300, -2.0)
    for cons in ("AAAAAAAAAAAA", "TTTTTTTTTTTT"):
        w, b = fuzzy(cons, 1)
        add(w / 3.0, b / 3.0, "max", 0, 300, -0.8)
    for cons in ("CACACACACACACA", "TGTGTGTGTGTGTG"):
        w, b = fuzzy(cons, 1)
        add(w / 3.0, b / 3.0, "max", 0, 300, -0.8)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    intercept = offset[0] + 2.7
    bvec = np.array([0.0, intercept])
    return {"filters": filters, "V": V, "b": bvec}
