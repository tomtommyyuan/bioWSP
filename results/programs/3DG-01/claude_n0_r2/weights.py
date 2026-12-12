import numpy as np

# Hand-set model: score = log-odds that a CTCF site pair is a published GM12878 loop.
# All evidence is written into logits[1]; logits[0] stays 0, so score = logits[1].

# --- distance prior (log-odds, natural log units, vs. log10 distance) ---------------
# Loop sizes (Rao et al. 2014-style HiCCUPS calls) peak around 1e5-3e5 bp in log space,
# while the number of candidate pairs per log-distance bin grows ~ proportionally to d.
# Their ratio gives a log-odds curve peaking near ~100 kb and falling steeply beyond 1 Mb.
# Piecewise-linear knots (log10 d, relative log-odds):
DIST_KNOTS = [(4.3, -2.0), (4.7, -0.4), (5.0, 0.0), (5.3, -0.35),
              (5.6, -1.4), (6.0, -3.9), (6.3, -6.7)]

# --- per-site anchor strength ---------------------------------------------------
W_OCC_SIDE = 1.0      # per unit log1p(fold enrichment), each site
W_OCC_MIN = 0.5       # extra weight on the weaker site (weakest-link)
W_BITS_SIDE = 0.04    # per motif bit, each site
W_BITS_MIN = 0.04
W_ABSENT = -0.8       # no motif in the peak: weaker / indirect binding, no orientation

# --- orientation (convergent rule) ---------------------------------------------
# a*(oL - oR) + c*conv : convergent = 2a + c, tandem = 0, divergent = -2a
W_ORIENT = 0.35
W_CONV = 1.7
# gated bonus: convergent pairs with two confident motifs (orientation reliable)
W_CONV_STRONG = 0.08  # per bit of motif_bits_min above 10, only if convergent
CONV_GATE_K = 40.0
W_TIED = -0.2         # orientation undetermined -> orientation term unreliable

# reference pair (medians) gets this log-odds at the peak distance, tandem orientation
BASE_LOGODDS = -5.0
MED = dict(occ_side=4.87, occ_min=4.20, bits_side=13.6, bits_min=10.3)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    pos = cls["called_loop"]
    nf = len(features)

    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    w = W0[pos]

    # distance: base slope of the first segment + hinges at the later knots
    d = idx["log10_distance_bp"]
    xs = [k[0] for k in DIST_KNOTS]
    ys = [k[1] for k in DIST_KNOTS]
    slopes = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    w[d] = slopes[0]
    bias = ys[0] - slopes[0] * xs[0]
    hinges = [(xs[i], slopes[i] - slopes[i - 1]) for i in range(1, len(slopes))]

    # occupancy
    w[idx["occupancy_left"]] = W_OCC_SIDE
    w[idx["occupancy_right"]] = W_OCC_SIDE
    w[idx["occupancy_min"]] = W_OCC_MIN
    bias -= 2 * W_OCC_SIDE * MED["occ_side"] + W_OCC_MIN * MED["occ_min"]

    # motif strength / presence
    w[idx["motif_bits_left"]] = W_BITS_SIDE
    w[idx["motif_bits_right"]] = W_BITS_SIDE
    w[idx["motif_bits_min"]] = W_BITS_MIN
    bias -= 2 * W_BITS_SIDE * MED["bits_side"] + W_BITS_MIN * MED["bits_min"]
    w[idx["motif_absent_left"]] = W_ABSENT
    w[idx["motif_absent_right"]] = W_ABSENT

    # orientation
    w[idx["motif_orientation_left"]] = W_ORIENT
    w[idx["motif_orientation_right"]] = -W_ORIENT
    w[idx["convergent_orientation"]] = W_CONV
    w[idx["motif_orientation_tied_left"]] = W_TIED
    w[idx["motif_orientation_tied_right"]] = W_TIED

    bias += BASE_LOGODDS
    b[pos] = bias

    # hidden layer
    H = len(hinges) + 1
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (knot, dslope) in enumerate(hinges):
        W1[j, d] = 1.0
        b1[j] = -knot
        W2[pos, j] = dslope
    # gated convergent-and-strong-motif unit: relu(K*(conv-1) + bits_min - 10)
    j = len(hinges)
    W1[j, idx["convergent_orientation"]] = CONV_GATE_K
    W1[j, idx["motif_bits_min"]] = 1.0
    b1[j] = -CONV_GATE_K - 10.0
    W2[pos, j] = W_CONV_STRONG

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
