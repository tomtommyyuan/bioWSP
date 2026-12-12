import numpy as np

# Hand-set prior knowledge (no fitting).
# Distance: published loops (Rao et al. 2014, GM12878) have a roughly log-normal size
# distribution with median ~185 kb; candidate pairs at distance d grow ~ proportional to d
# (per unit log d). Per-pair log-odds of being a loop therefore is
#   f(u) = -(u - MU)^2 / (2 SD^2) - ln(10) * u,  u = log10(d)
MU = 5.27
SD = 0.26
KNOTS = np.round(np.arange(4.3, 6.31, 0.1), 2)  # ReLU hinge positions

# Orientation (convergent rule): ~90% of loops with motifs at both ends are convergent,
# ~1% divergent, rest tandem; among random pairs each orientation is ~25%.
A_ORIENT = 1.0   # +A*o_left - A*o_right  -> divergent gets -2A, tandem 0, convergent +2A
C_CONV = 3.6   # extra bonus for convergent

W_OCC_SIDE = 1.4   # per log1p(fold enrichment), each site
W_OCC_MIN = 1.0   # weaker site matters extra (both anchors must be strongly bound)
W_BITS_SIDE = 0.04
W_BITS_MIN = 0.03
W_ABSENT = -0.2
W_TIED = -0.3      # orientation not determined -> orientation bonus unreliable


def f_dist(u):
    return -(u - MU) ** 2 / (2 * SD ** 2) - np.log(10) * u


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["called_loop"]
    nF = len(features)

    W0 = np.zeros((2, nF))
    b = np.zeros(2)
    w = W0[pos]
    w[idx["occupancy_left"]] = W_OCC_SIDE
    w[idx["occupancy_right"]] = W_OCC_SIDE
    w[idx["occupancy_min"]] = W_OCC_MIN
    w[idx["motif_bits_left"]] = W_BITS_SIDE
    w[idx["motif_bits_right"]] = W_BITS_SIDE
    w[idx["motif_bits_min"]] = W_BITS_MIN
    w[idx["motif_orientation_left"]] = A_ORIENT
    w[idx["motif_orientation_right"]] = -A_ORIENT
    w[idx["convergent_orientation"]] = C_CONV
    w[idx["motif_absent_left"]] = W_ABSENT
    w[idx["motif_absent_right"]] = W_ABSENT
    w[idx["motif_orientation_tied_left"]] = W_TIED
    w[idx["motif_orientation_tied_right"]] = W_TIED

    # Piecewise-linear distance term: slope below first knot in W0, slope changes in hinges.
    ku = KNOTS
    vals = f_dist(ku)
    slopes = np.diff(vals) / np.diff(ku)          # slope on each segment
    s0 = slopes[0]
    dslopes = np.diff(slopes)                     # changes at interior knots
    hinge_pos = ku[1:-1]
    # beyond the last knot keep last slope (no extra hinge)
    H = len(hinge_pos)
    W1 = np.zeros((H, nF))
    W1[:, idx["log10_distance_bp"]] = 1.0
    b1 = -hinge_pos.copy()
    W2 = np.zeros((2, H))
    W2[pos] = dslopes
    w[idx["log10_distance_bp"]] = s0
    # center so that score at u = KNOTS[0] equals f there, minus an overall offset
    offset = -13.0
    b[pos] = vals[0] - s0 * ku[0] + offset
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
