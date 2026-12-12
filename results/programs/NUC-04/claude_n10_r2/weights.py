import numpy as np

# Column order A, C, G, T
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
W_CG = 40.0  # weight on CpG dinucleotide frequency
W_GC = 6.0  # weight on G+C fraction


def _logodds(probs, bg=0.25, floor=0.02):
    """probs: list of dicts base->prob. Returns (w, 4) log2-odds matrix."""
    m = np.zeros((len(probs), 4))
    for j, p in enumerate(probs):
        rest = 1.0 - sum(p.values())
        missing = [b for b in "ACGT" if b not in p]
        for b in "ACGT":
            q = p.get(b, rest / len(missing) if missing else 0.0)
            m[j, IDX[b]] = np.log2(max(q, floor) / bg)
    return m


def _revcomp(m):
    # reverse positions, swap A<->T and C<->G
    return m[::-1, ::-1].copy()


# TBP / TATA-box matrix (Bucher 1990 style): S T A T A W A W R
TATA_PROBS = [
    {"G": 0.35, "C": 0.35, "A": 0.15, "T": 0.15},
    {"T": 0.90, "A": 0.06, "C": 0.02, "G": 0.02},
    {"A": 0.94, "T": 0.04, "C": 0.01, "G": 0.01},
    {"T": 0.85, "A": 0.12, "C": 0.02, "G": 0.01},
    {"A": 0.75, "T": 0.23, "C": 0.01, "G": 0.01},
    {"A": 0.60, "T": 0.38, "C": 0.01, "G": 0.01},
    {"A": 0.90, "T": 0.06, "G": 0.03, "C": 0.01},
    {"A": 0.50, "T": 0.40, "G": 0.07, "C": 0.03},
    {"A": 0.40, "G": 0.40, "T": 0.10, "C": 0.10},
]

# Initiator (Inr), YYANWYY with A at +1
INR_PROBS = [
    {"C": 0.45, "T": 0.45, "A": 0.05, "G": 0.05},
    {"C": 0.60, "T": 0.30, "A": 0.05, "G": 0.05},
    {"A": 0.85, "G": 0.08, "C": 0.04, "T": 0.03},
    {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25},
    {"A": 0.40, "T": 0.45, "C": 0.08, "G": 0.07},
    {"C": 0.45, "T": 0.45, "A": 0.05, "G": 0.05},
    {"C": 0.45, "T": 0.45, "A": 0.05, "G": 0.05},
]


def build(features, classes):
    filters = []
    weights = []

    tata = _logodds(TATA_PROBS)
    tata_rc = _revcomp(tata)
    tmax = tata.max(axis=1).sum()
    tbias = -(tmax - 8.0)  # graded: passes matches within 8 bits of consensus

    # Plus-strand promoter: TSS at 49; TATA 'T' at about -31 (-36..-24) -> motif start (S pos) ~ 49-32 = 17
    filters.append({"weight": tata, "bias": float(tbias), "pool": "max", "start": 9, "end": 28})
    weights.append(0.6)
    # Minus-strand promoter: TSS at 10; TATA occupies forward ~ 10+24..10+32; rc motif start ~ 33
    # (TATA first T at rc index 7 -> forward pos start+7; covers about -24..-42)
    filters.append({"weight": tata_rc, "bias": float(tbias), "pool": "max", "start": 27, "end": 46})
    weights.append(0.6)

    # Inr at TSS
    inr = _logodds(INR_PROBS)
    inr_rc = _revcomp(inr)
    imax = inr.max(axis=1).sum()
    ibias = -(imax - 4.0)
    # plus: A(+1) at 49 -> motif start 47
    filters.append({"weight": inr, "bias": float(ibias), "pool": "max", "start": 43, "end": 52})
    weights.append(0.15)
    # minus: rc motif, T (complement of A+1) at 10, rc index: A at idx2 -> rc idx 4 -> start 6
    filters.append({"weight": inr_rc, "bias": float(ibias), "pool": "max", "start": 2, "end": 11})
    weights.append(0.15)

    # GC content over the window (mean of indicator)
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 300})
    weights.append(W_GC)  # GC fraction: background ~0.41, promoter-proximal ~0.5+

    # CpG dinucleotide frequency
    cg = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    filters.append({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": 299})
    weights.append(W_CG)  # CpG freq: background ~0.01, promoters several-fold higher

    w = np.array(weights)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = w / 2
    V[0] = -w / 2
    # offset: expected background contributions
    offset = W_GC * 0.42 + W_CG * 0.012 + 0.6 * 2.0
    b = np.array([offset / 2, -offset / 2])
    return {"filters": filters, "V": V, "b": b}
