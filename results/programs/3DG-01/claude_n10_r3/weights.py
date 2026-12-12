import numpy as np

# Hand-set log-odds model for "is this CTCF site pair a published GM12878 loop".
# All evidence goes into logits[1]; logits[0] stays 0, so score = logits[1].

# Distance profile (log-odds as a function of L = log10 distance), piecewise linear:
#   slope +2 below 10^4.8 (very short loops are hard to call next to the diagonal),
#   flat 63-140 kb (the per-pair loop probability peaks here),
#   then falling, as the number of candidate pairs grows ~linearly with distance
#   while the loop-size distribution decays beyond a few hundred kb.
DIST_SLOPE0 = 2.0
DIST_KNOTS = [(4.8, -2.0), (5.15, -3.5), (5.8, -1.5)]

W_OCC_MIN = 1.8      # the weaker site's occupancy limits loop strength
W_OCC_EACH = 0.4     # each site's own occupancy
W_BITS_MIN = 0.08  # motif strength of the weaker site
W_ORI = 0.8          # left motif pointing right (+), right motif pointing left (-)
W_CONV = 2.0       # extra for both: convergent rule
BIAS = -27.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cl = {c: i for i, c in enumerate(classes)}
    pos = cl["called_loop"]
    nf = len(features)

    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    w = W0[pos]
    w[idx["log10_distance_bp"]] = DIST_SLOPE0
    w[idx["occupancy_min"]] = W_OCC_MIN
    w[idx["occupancy_left"]] = W_OCC_EACH
    w[idx["occupancy_right"]] = W_OCC_EACH
    w[idx["motif_bits_min"]] = W_BITS_MIN
    w[idx["motif_orientation_left"]] = W_ORI
    w[idx["motif_orientation_right"]] = -W_ORI
    w[idx["convergent_orientation"]] = W_CONV
    b[pos] = BIAS

    H = len(DIST_KNOTS)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (t, k) in enumerate(DIST_KNOTS):
        W1[h, idx["log10_distance_bp"]] = 1.0
        b1[h] = -t
        W2[pos, h] = k
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
