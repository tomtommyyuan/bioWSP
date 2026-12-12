import numpy as np

# Hand-set weights (no fitting). Score = logit(detected) - logit(not_detected).
# Each weight is in "logit per training SD" for scaled inputs, per unit for 0/1 flags.
WEIGHTS = {
    # Contact probability falls steeply with genomic distance; CHiCAGO power too.
    "log10_distance": -1.0,
    # Enhancer-side coverage fractions: ambiguous (high fraction partly = short
    # fragment = fewer reads), so kept small.
    "other_end_enhancer_fraction": 0.2,
    "other_end_h3k4me1_fraction": 0.0,
    "other_end_h3k27ac_fraction": 0.2,
    # Stronger enhancer marks -> stronger, more frequent contacts.
    "other_end_h3k4me1_signal": 0.2,
    "other_end_h3k27ac_signal": 0.4,
    # Active promoters engage in more enhancer loops.
    "bait_h3k4me1_fraction": 0.0,
    "bait_h3k27ac_fraction": 0.3,
    "bait_h3k4me1_signal": 0.3,
    "bait_h3k27ac_signal": 0.6,
    "bait_h3k4me1_present": 0.6,
    "bait_h3k27ac_present": 1.6,
}
BIAS = -3.5

# Short-range hinge: CHiCAGO's distance-dependent background is highest at the
# shortest separations, so its power to call contacts there is limited. Below
# scaled distance SHORT_KNEE (~65 kb) the distance gain is flattened by adding
# SHORT_SLOPE * relu(SHORT_KNEE - d).
USE_SHORT_HINGE = False  # tested on dev: hurt (AUPRC 0.1226 vs 0.1323), so off
SHORT_KNEE = -1.5
SHORT_SLOPE = 1.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("detected")
    W0 = np.zeros((2, len(features)))
    for name, w in WEIGHTS.items():
        W0[pos, idx[name]] = w
    b = np.zeros(2)
    b[pos] = BIAS
    out = {"W0": W0, "b": b}
    if USE_SHORT_HINGE:
        W1 = np.zeros((1, len(features)))
        W1[0, idx["log10_distance"]] = -1.0
        b1 = np.array([SHORT_KNEE * 1.0])  # relu(-d + KNEE) = relu(KNEE - d)
        W2 = np.zeros((2, 1))
        W2[pos, 0] = SHORT_SLOPE
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
