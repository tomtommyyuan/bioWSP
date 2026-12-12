"""Hand-set priors for monocyte promoter--enhancer contact detection.

No parameters are estimated from examples. Positive scores favor detection.
"""

import numpy as np


def build(features, classes):
    """Return an additive model with bounded chromatin contributions."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != 12 or len(classes) != 2:
        raise ValueError("Expected twelve distinct features and two classes")
    detected = classes.index("detected")
    classes.index("not_detected")

    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)

    # Contact frequency falls with genomic separation. CHiCAGO accounts for
    # background distance effects, so this is a detection-ranking prior, not
    # an asserted physical contact law or a reconstruction of its score.
    w0[detected, idx["log10_distance"]] = -1.10

    # Mean-imputed promoter signals contribute zero when their peak is absent.
    # Presence supplies separate, modest evidence of promoter activity.
    w0[detected, idx["bait_h3k4me1_present"]] = 0.06
    w0[detected, idx["bait_h3k27ac_present"]] = 0.35

    # Conservative operating offset for a rare detected class. This is not a
    # fitted calibration; an additive offset cannot change AUPRC or AUROC.
    bias[detected] = -3.80

    hidden_rows = []
    hidden_biases = []
    output_weights = []

    def hinge(name, sign, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = sign
        hidden_rows.append(row)
        hidden_biases.append(offset)
        output_weights.append(weight)

    def bounded(name, weight, lower, upper):
        # weight * clip(x, lower, upper), exactly expressed using two ReLUs.
        bias[detected] += weight * lower
        hinge(name, 1.0, -lower, weight)
        hinge(name, 1.0, -upper, -weight)

    # All candidates already have both enhancer marks. Intensity therefore
    # refines that existing evidence rather than serving as a new classifier
    # of enhancer identity. Acetylation receives more weight than H3K4me1.
    # Joint coverage and H3K27ac coverage are nearly redundant, so their total
    # weight is small. Caps limit domination by skewed coverage/signal tails.
    terms = (
        # feature                              weight  lower  upper
        ("other_end_enhancer_fraction",           0.14, -0.84, 2.50),
        ("other_end_h3k4me1_fraction",            0.05, -2.17, 0.93),
        ("other_end_h3k27ac_fraction",            0.04, -0.84, 2.50),
        ("other_end_h3k4me1_signal",              0.18, -2.50, 2.00),
        ("other_end_h3k27ac_signal",              0.42, -1.66, 2.50),
        ("bait_h3k4me1_fraction",                 0.04, -1.09, 2.00),
        ("bait_h3k27ac_fraction",                 0.10, -0.50, 2.50),
        ("bait_h3k4me1_signal",                   0.07, -2.50, 2.50),
        ("bait_h3k27ac_signal",                   0.22, -2.40, 2.50),
    )
    for name, weight, lower, upper in terms:
        bounded(name, weight, lower, upper)

    # Below -2 SD, temper the proximity bonus: high short-range background
    # does not itself establish significant enrichment. The distance slope
    # remains negative (-0.80 there versus -1.10 elsewhere).
    hinge("log10_distance", -1.0, -2.0, -0.30)

    w1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    w2[detected] = output_weights
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
