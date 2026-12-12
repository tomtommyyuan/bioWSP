import numpy as np

# Each input is passed through a hand-built piecewise-linear approximation of
#     h(x) = log2(1 + x / c)
# where c is roughly "one peak's worth" of that feature (exact at x = c*(2^k - 1)).
# The score is a weighted sum of these log-like terms. Summing logs of CTCF and
# RAD21 occupancy behaves like a product, i.e. an AND of "CTCF bound" and
# "cohesin bound", which is the signature of a strong insulation boundary.
#
# name: (unit scale c, number of knots K, weight on h)
SPEC = {
    # local (+-25 kb) occupancy: the main evidence
    "ctcf_peak_density_25kb":   (0.02,  5, 0.8),   # 0.02/kb = one peak in the 50 kb window
    "ctcf_signal_sum_25kb":     (100.0, 5, 1.0),
    "rad21_peak_density_25kb":  (0.02,  5, 0.8),
    "rad21_signal_sum_25kb":    (50.0,  5, 1.2),   # cohesin accumulation is the best boundary-strength marker
    # broad (+-100 kb) context: CTCF/cohesin-rich, gene-dense neighbourhoods hold more boundaries
    "ctcf_peak_density_100kb":  (0.01,  4, 0.2),
    "ctcf_signal_sum_100kb":    (300.0, 4, 0.2),
    "rad21_peak_density_100kb": (0.01,  4, 0.2),
    "rad21_signal_sum_100kb":   (200.0, 4, 0.3),
    # sequence motif: weak, mostly-unbound evidence
    "ctcf_motif_density_25kb":  (0.02,  5, 0.2),
    "ctcf_motif_density_100kb": (0.01,  4, 0.1),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("strong_boundary")
    neg = classes.index("not_a_boundary")
    D = len(features)

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    rows_W1, rows_b1, w2 = [], [], []

    for name, (c, K, w) in SPEC.items():
        j = idx[name]
        # linear part: slope 1/c from x = 0 (inputs are non-negative)
        W0[pos, j] += w / c
        # hinges: at knot c*(2^k - 1) the slope drops from 1/(c 2^(k-1)) to 1/(c 2^k)
        for k in range(1, K + 1):
            r = np.zeros(D)
            r[j] = 1.0
            rows_W1.append(r)
            rows_b1.append(-c * (2 ** k - 1))
            w2.append(-w / (c * 2 ** k))

    H = len(rows_W1)
    W1 = np.array(rows_W1)
    b1 = np.array(rows_b1)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(w2)
    W0[neg] = 0.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
