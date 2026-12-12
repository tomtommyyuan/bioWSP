import numpy as np

# Hand-set log-odds model for "this CTCF site pair is a published GM12878 Hi-C loop".
# score = logit(called) - logit(not called); all weights go into class 1, class 0 is zero.

# Distance prior: log-odds as a piecewise-linear function of L = log10(distance).
# Candidate pairs grow ~10x per decade of distance while called loops peak around
# 50-300 kb and become rare towards 2 Mb; near the diagonal (20-40 kb) detection is weak.
DIST_START = 4.3          # 20 kb
DIST_START_VALUE = -1.2
DIST_SLOPE0 = 4.0         # rising slope from 20 kb to ~40 kb
# (knot, change of slope)
DIST_HINGES = [
    (4.6, -3.33),
    (4.9, -1.33),
    (5.2, -2.0),
    (5.5, -1.33),
    (5.8, -0.33),
    (6.1, -0.67),
]

# Occupancy (log1p fold enrichment): loop anchors are the strongly bound CTCF/cohesin sites.
W_OCC_MIN = 1.2
W_OCC_SIDE = 0.4

# Motif strength (bits) above the scan threshold.
W_BITS_MIN = 0.09
W_BITS_SIDE = 0.02
W_ABSENT = -0.7           # per side without a motif match

# Orientation: convergent >> tandem >> divergent.
W_ORIENT_DIFF = 0.5       # * (o_left - o_right): favours left '+' and right '-'
W_CONVERGENT = 2.0       # extra for the convergent configuration
W_DIVERGENT = -1.5        # extra for left '-' / right '+'

BIAS = -13.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    n = len(features)
    pos = cls['called_loop']

    w = np.zeros(n)
    w[idx['occupancy_min']] = W_OCC_MIN
    w[idx['occupancy_left']] = W_OCC_SIDE
    w[idx['occupancy_right']] = W_OCC_SIDE
    w[idx['motif_bits_min']] = W_BITS_MIN
    w[idx['motif_bits_left']] = W_BITS_SIDE
    w[idx['motif_bits_right']] = W_BITS_SIDE
    w[idx['motif_absent_left']] = W_ABSENT
    w[idx['motif_absent_right']] = W_ABSENT
    w[idx['motif_orientation_left']] = W_ORIENT_DIFF
    w[idx['motif_orientation_right']] = -W_ORIENT_DIFF
    w[idx['convergent_orientation']] = W_CONVERGENT
    # linear part of the distance prior
    w[idx['log10_distance_bp']] = DIST_SLOPE0
    bias = BIAS + DIST_START_VALUE - DIST_SLOPE0 * DIST_START

    # hidden units: distance hinges + divergent detector
    H = len(DIST_HINGES) + 1
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (knot, dslope) in enumerate(DIST_HINGES):
        W1[k, idx['log10_distance_bp']] = 1.0
        b1[k] = -knot
        W2[pos, k] = dslope
    # divergent: relu(-o_left + o_right - 1) = 1 only for (-1, +1)
    k = len(DIST_HINGES)
    W1[k, idx['motif_orientation_left']] = -1.0
    W1[k, idx['motif_orientation_right']] = 1.0
    b1[k] = -1.0
    W2[pos, k] = W_DIVERGENT

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    b[pos] = bias
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
