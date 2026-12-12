import numpy as np

# Hand-set log-odds model (natural-log units) for "this CTCF site pair is a published GM12878 loop".
# score = logits[1] - logits[0]; all weights live in row 1, row 0 is zero.
#
# Distance: candidates are spread roughly uniformly in linear distance up to 2 Mb (median ~1 Mb), while
# published loops have a median of ~185 kb with few calls below ~40 kb.  The log ratio of loop density
# to candidate density per log10-distance therefore peaks near 100 kb and falls steeply beyond it.
# This is encoded by a linear slope plus relu hinges (hidden layer).
D_PEAK = 5.0          # log10(100 kb)
SLOPE_UP = 2.5        # rise per log10 unit below the peak
DROP = 6.0            # slope change at the peak  -> net -3.5 per log10 unit above 100 kb
D_FAR = 5.8           # ~630 kb: loops become rarer still (and big-anchor calls get excluded)
DROP_FAR = 2.0        # net -5.5 per log10 unit above ~630 kb
D_NEAR = 4.6          # ~40 kb: below this the caller's donut / resolution rarely yields a call
DROP_NEAR = 2.0       # extra fall per log10 unit below ~40 kb

# Reference (approximate median) values so the bias is interpretable.
OCC_MED, OCC_MIN_MED, BITS_MED, BITS_MIN_MED = 4.87, 4.20, 13.5, 10.3


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    pos = cls["called_loop"]
    n = len(features)

    w = np.zeros(n)
    bias = -5.6

    # distance: linear part (hinges below)
    w[idx["log10_distance_bp"]] = SLOPE_UP
    bias -= SLOPE_UP * D_PEAK

    # CTCF occupancy: both anchors must be strongly bound; the weaker one matters most.
    w[idx["occupancy_min"]] = 0.8
    w[idx["occupancy_left"]] = 0.3
    w[idx["occupancy_right"]] = 0.3
    bias -= 0.8 * OCC_MIN_MED + 0.3 * OCC_MED * 2

    # Motif strength: a strong cognate motif makes a stable extrusion barrier.
    w[idx["motif_bits_min"]] = 0.04
    w[idx["motif_bits_left"]] = 0.02
    w[idx["motif_bits_right"]] = 0.02
    bias -= 0.04 * BITS_MIN_MED + 0.02 * BITS_MED * 2

    # Orientation (convergent rule): left motif on + (pointing right/inward) and right motif on -
    # (pointing left/inward) are each favourable; the convergent pair gets an extra bonus.
    #   convergent = 2*0.6 + 1.4 = +2.6, tandem = 0, divergent = -1.2 (both motifs present)
    w[idx["motif_orientation_left"]] = 0.6
    w[idx["motif_orientation_right"]] = -0.6
    w[idx["convergent_orientation"]] = 1.4

    # No motif at an anchor: small extra penalty beyond its zero motif score.
    w[idx["motif_absent_left"]] = -0.2
    w[idx["motif_absent_right"]] = -0.2
    # tied orientation: orientation uninformative; leave at 0.

    W0 = np.zeros((len(classes), n))
    b = np.zeros(len(classes))
    W0[pos] = w
    b[pos] = bias

    # Hidden layer: distance hinges.
    H = 3
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    d = idx["log10_distance_bp"]
    W1[0, d] = 1.0; b1[0] = -D_PEAK; W2[pos, 0] = -DROP        # relu(u - 5.0)
    W1[1, d] = 1.0; b1[1] = -D_FAR; W2[pos, 1] = -DROP_FAR     # relu(u - 5.8)
    W1[2, d] = -1.0; b1[2] = D_NEAR; W2[pos, 2] = -DROP_NEAR   # relu(4.6 - u)

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
