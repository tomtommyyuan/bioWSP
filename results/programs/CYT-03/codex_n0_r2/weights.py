import numpy as np


def build(features, classes):
    """Hand-set BCR/FcR activation score; no fitting or external inputs.

    All thresholds are in asinh(signal / 5) units. They are broad heuristic
    operating ranges, not estimates of marker-specific reference levels.
    """
    expected_features = {
        "pNFkB", "pp38", "pStat5", "pAkt", "pStat1", "pSHP2",
        "pZap70", "pStat3", "pSlp76", "pBtk", "pPlcg2", "pErk",
        "pLat", "pS6",
    }
    if len(features) != 14 or set(features) != expected_features:
        raise ValueError("Expected the 14 phospho-protein feature names")
    if len(classes) != 2 or set(classes) != {"Reference", "BCR-XL"}:
        raise ValueError("Expected Reference and BCR-XL classes")

    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    rows, offsets, gains = [], [], []

    def hinge(coefficients, offset, gain):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        rows.append(row)
        offsets.append(offset)
        gains.append(gain)

    # Marker, onset, shoulder, ceiling, initial slope.
    # PLCgamma2 and sustained S6 activation carry the most evidence. ERK
    # and BTK support the receptor pathway. The broader activation markers
    # receive less weight because they also reflect other PBMC processes.
    marker_rules = (
        ("pPlcg2", 0.45, 3.20, 5.20, 1.00),
        ("pS6",    0.45, 3.60, 5.60, 0.90),
        ("pErk",   0.50, 3.20, 5.20, 0.60),
        ("pBtk",   0.55, 3.00, 5.00, 0.45),
        ("pNFkB",  0.65, 3.40, 5.40, 0.30),
        ("pp38",   0.65, 3.20, 5.20, 0.25),
        ("pAkt",   0.45, 3.00, 5.00, 0.25),
    )
    tail_fraction = 0.15
    for name, onset, shoulder, ceiling, slope in marker_rules:
        # Zero below onset, full slope to shoulder, 15% slope to ceiling,
        # then constant. A weak tail preserves some high-signal ranking.
        hinge({name: 1.0}, -onset, slope)
        hinge({name: 1.0}, -shoulder, -slope * (1.0 - tail_fraction))
        hinge({name: 1.0}, -ceiling, -slope * tail_fraction)

    # Complementary evidence from pairs of signaling readouts.
    # With u=x_a/scale and v=x_b/scale, the three units implement
    # relu(u+v-1) - relu(u-1) - relu(v-1).
    # For nonnegative inputs this lies in [0, 1], cannot exceed either
    # u or v, and becomes 1 when both exceed 1. A single arbitrarily high
    # marker with its partner at zero contributes zero. Negative signals
    # can give a small penalty for an unsupported high partner.
    pair_rules = (
        ("pPlcg2", "pS6",   2.00, 0.55),
        ("pBtk",   "pPlcg2", 1.80, 0.30),
        ("pErk",   "pS6",   2.00, 0.35),
        ("pNFkB",  "pp38",  2.20, 0.18),
    )
    for first, second, scale, strength in pair_rules:
        reciprocal = 1.0 / scale
        hinge({first: reciprocal, second: reciprocal}, -1.0, strength)
        hinge({first: reciprocal}, -1.0, -strength)
        hinge({second: reciprocal}, -1.0, -strength)

    # No standalone evidence from STATs, SHP2, ZAP70, SLP76, or LAT:
    # without cell-type markers or antibody-specific calibration, their
    # activity is insufficiently specific to this stimulus.
    W1 = np.stack(rows)
    b1 = np.asarray(offsets, dtype=np.float64)
    score_gains = np.asarray(gains, dtype=np.float64)

    # Symmetric logits make their difference exactly the constructed score.
    # This intercept is a heuristic decision threshold, not calibrated odds;
    # it does not affect AUROC.
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    for label, sign in (("Reference", -1.0), ("BCR-XL", 1.0)):
        row = class_idx[label]
        b[row] = sign * (-1.40) / 2.0
        W2[row] = sign * score_gains / 2.0

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": b,
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
