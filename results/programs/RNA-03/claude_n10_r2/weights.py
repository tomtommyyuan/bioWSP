import numpy as np

# Hand-written model of RBFOX2 binding.
# RBFOX proteins bind (U)GCAUG through their RRM with very high specificity
# (GCAUG core; UGCAUG best; GCACG a weaker secondary site). eCLIP crosslink
# peaks sit within some tens of nt of the motif, so we scan the whole window,
# and give extra credit to motifs near the peak centre and to multiple copies.

L = 101
IDX = {"A": 0, "C": 1, "G": 2, "U": 3}


def motif(seq, mismatch=-1.0, match=1.0):
    w = np.full((len(seq), 4), mismatch)
    for i, ch in enumerate(seq):
        w[i, IDX[ch]] = match
    return w


def exact(seq, pool="max", start=0, end=None, mismatch=-1.0):
    """Filter that outputs 1 at an exact occurrence of seq, 0 elsewhere."""
    n = len(seq)
    if end is None:
        end = L - n + 1
    return dict(weight=motif(seq, mismatch), bias=-(n - 1.0), pool=pool,
                start=int(start), end=int(min(end, L - n + 1)))


def comp(letter_weights, pool="mean"):
    w = np.array([letter_weights], dtype=float)
    return dict(weight=w, bias=0.0, pool=pool, start=0, end=L)


def centre(n, half):
    c = L // 2
    return max(0, c - half - n // 2), min(L - n + 1, c + half - n // 2 + 1)


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    nW = L - 5 + 1
    m = 1.5  # overall motif strength relative to composition terms
    # core GCAUG presence and count
    add(exact("GCAUG"), m * 2.0)
    add(exact("GCAUG", pool="mean"), m * 0.6 * nW)
    # UGCAUG: the optimal site
    add(exact("UGCAUG"), m * 1.0)
    # GCAUG near the centre of the peak
    s, e = centre(5, 30)
    add(exact("GCAUG", start=s, end=e), m * 1.0)
    # secondary site GCACG
    add(exact("GCACG"), m * 0.6)
    add(exact("GCACG", pool="mean"), m * 0.2 * nW)
    # UGCAUGU / GCAUGU extensions
    add(exact("GCAUGU"), m * 0.3)

    # composition terms (A, C, G, U fractions)
    add(comp([1, 0, 0, 0]), 0.0)
    add(comp([0, 1, 0, 0]), 0.0)
    add(comp([0, 0, 1, 0]), 7.0)
    add(comp([0, 0, 0, 1]), 5.0)

    # G-run density
    add(exact("GGG", pool="mean"), 10.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # constant offset: does not change the ranking, only puts the decision
    # threshold roughly at "has a good GCAUG site in a typical context"
    b = np.array([0.0, -6.0])
    return dict(filters=filters, V=V, b=b)
