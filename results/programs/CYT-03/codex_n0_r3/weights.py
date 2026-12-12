"""Hand-written BCR/FcR response score; no fitting or external inputs."""

import numpy as np


# Coefficients are biological priors, not estimates from any observations.
_MARKER_WEIGHTS = (
    ("pPlcg2", 1.35),
    ("pErk", 1.05),
    ("pS6", 0.80),
    ("pBtk", 0.55),
    ("pNFkB", 0.45),
    ("pp38", 0.35),
    ("pAkt", 0.25),
    ("pZap70", 0.20),
    ("pSlp76", 0.10),
)

_PAIR_WEIGHTS = (
    ("pPlcg2", "pErk", 0.55),
    ("pPlcg2", "pS6", 0.40),
    ("pBtk", "pPlcg2", 0.25),
    ("pErk", "pS6", 0.35),
    ("pp38", "pNFkB", 0.20),
)


def build(features, classes):
    """Return the prescribed two-logit ReLU network in the supplied order."""
    expected = {
        "pNFkB", "pp38", "pStat5", "pAkt", "pStat1", "pSHP2",
        "pZap70", "pStat3", "pSlp76", "pBtk", "pPlcg2",
        "pErk", "pLat", "pS6",
    }
    if len(features) != 14 or set(features) != expected:
        raise ValueError("Expected the 14 phospho-protein feature names.")
    if len(classes) != 2 or set(classes) != {"Reference", "BCR-XL"}:
        raise ValueError("Expected Reference and BCR-XL classes.")

    index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    rows, offsets, coefficients = [], [], []

    def hinge(terms, threshold, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for marker, multiplier in terms:
            row[index[marker]] = multiplier
        rows.append(row)
        offsets.append(-threshold)
        coefficients.append(coefficient)

    # Each marker has slope 0 below 0.10, 1 between 0.10 and 1.60,
    # 0.30 between 1.60 and 4.20, and 0 above 4.20, before weighting.
    # Thus negative background is ignored and extreme single signals saturate.
    for marker, weight in _MARKER_WEIGHTS:
        hinge(((marker, 1.0),), 0.10, weight)
        hinge(((marker, 1.0),), 1.60, -0.70 * weight)
        hinge(((marker, 1.0),), 4.20, -0.30 * weight)

    # With a=x[first]-0.30, b=x[second]-0.30, t=1.40, use
    # relu(a+b-t)-relu(a-t)-relu(b-t).
    # For a,b >= 0 this equals max(0, min(a,b,a+b-t,t)), rewarding
    # joint activation without an unlimited bonus for one high marker.
    # If one marker is below 0.30, discordance can give a small penalty;
    # unlike the marginal terms this expression is not globally bounded below.
    for first, second, weight in _PAIR_WEIGHTS:
        hinge(((first, 1.0), (second, 1.0)), 2.00, weight)
        hinge(((first, 1.0),), 1.70, -weight)
        hinge(((second, 1.0),), 1.70, -weight)

    score_weights = np.asarray(coefficients, dtype=np.float64)
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    for label, sign in (("Reference", -1.0), ("BCR-XL", 1.0)):
        position = class_index[label]
        w2[position] = 0.5 * sign * score_weights
        # A conservative, uncalibrated decision threshold. It cannot affect AUC.
        bias[position] = 0.5 * sign * -3.0

    return {
        "W0": np.zeros((2, len(features)), dtype=np.float64),
        "b": bias,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": w2,
    }
