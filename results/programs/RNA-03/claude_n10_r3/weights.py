import numpy as np

IDX = {"A": 0, "C": 1, "G": 2, "U": 3}


def kmer(seq, exact_only=True, pool="max", start=None, end=None):
    """One-hot filter for a k-mer. With exact_only the relu output is 1 only for an exact match;
    otherwise it is 2 for an exact match and 1 for one mismatch."""
    L = len(seq)
    w = np.zeros((L, 4))
    for j, c in enumerate(seq):
        if c == "N":
            continue
        if c == "Y":
            w[j, IDX["C"]] = w[j, IDX["U"]] = 1.0
        elif c == "R":
            w[j, IDX["A"]] = w[j, IDX["G"]] = 1.0
        else:
            w[j, IDX[c]] = 1.0
    n = sum(1 for c in seq if c != "N")
    bias = -(n - 1) if exact_only else -(n - 2)
    f = {"weight": w, "bias": float(bias), "pool": pool}
    if start is not None:
        f["start"] = start
    if end is not None:
        f["end"] = end
    return f


def comp(letters, pool="mean"):
    """Single-position composition filter: mean pool gives the fraction of the given letters."""
    w = np.zeros((1, 4))
    for c in letters:
        w[0, IDX[c]] = 1.0
    return {"weight": w, "bias": 0.0, "pool": pool}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    NPOS = 96.0  # approx. number of positions for mean pooling -> counts

    # Canonical RBFOX site: (U)GCAUG.
    add(kmer("UGCAUG"), 2.0)                       # any full site in window
    add(kmer("UGCAUG", pool="mean"), 1.0 * NPOS)   # each extra full site
    add(kmer("GCAUG"), 1.5)                        # core pentamer
    add(kmer("GCAUG", pool="mean"), 0.7 * NPOS)    # additional cores
    add(kmer("GCAUG", start=25, end=72), 0.8)      # close to the peak centre
    # Secondary (lower affinity) sites.
    add(kmer("GCACG"), 0.5)
    add(kmer("GCACG", pool="mean"), 0.3 * NPOS)
    add(kmer("GCUUG", pool="mean"), 0.15 * NPOS)
    add(kmer("GUAUG", pool="mean"), 0.1 * NPOS)

    # Weak tie-breaker: composition (fraction of G+U in window).
    add(comp("G"), 7.0)
    add(comp("U"), 2.5)
    add(comp("A"), -1.8)
    add(kmer("GUG", pool="mean"), 0.08 * NPOS)
    add(kmer("UGU", pool="mean"), 0.04 * NPOS)
    add(kmer("GGG", pool="mean"), 0.05 * NPOS)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # Constant offset: only shifts the decision threshold (ranking/AUPRC unaffected) so that
    # windows with roughly no motif and average composition are called not_enriched.
    b = np.array([0.0, -3.5])
    return {"filters": filters, "V": V, "b": b}
