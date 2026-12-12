"""Hand-specified BCR/FcR score, selected using the permitted dev evaluations.

Writing s = pS6 and e = pErk, the logit difference is
    .75*s + .25*e + .5*min(s, e)
    - .25*pPlcg2 - .125*pBtk - .0625*pZap70 - 1.5.
All coefficients are fixed by hand; build performs no fitting or I/O.
"""

import numpy as np


def build(features, classes):
    """Return symmetric logits whose difference is a signalling score."""
    # A modest proximal subtraction expresses the hypothesis of relatively
    # persistent downstream activity at 30 minutes, not inhibitory biology.
    marker_weights = {
        "pNFkB": 0.00,
        "pp38": 0.00,
        "pStat5": 0.00,
        "pAkt": 0.00,
        "pStat1": 0.00,
        "pSHP2": 0.00,
        "pZap70": -0.0625,
        "pStat3": 0.00,
        "pSlp76": 0.00,
        "pBtk": -0.125,
        "pPlcg2": -0.25,
        "pErk": 0.25,
        "pLat": 0.00,
        "pS6": 1.25,
    }
    score_weights = np.array([marker_weights[m] for m in features], dtype=float)
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    reference = classes.index("Reference")
    stimulated = classes.index("BCR-XL")
    w0[reference] = -0.5 * score_weights
    w0[stimulated] = 0.5 * score_weights
    bias[reference] = 0.75
    bias[stimulated] = -0.75
    # .75*S6 + .25*ERK + .5*min(S6, ERK) rewards joint activity.
    w1 = np.zeros((1, len(features)), dtype=float)
    w1[0, features.index("pS6")] = 1.0
    w1[0, features.index("pErk")] = -1.0
    b1 = np.zeros(1, dtype=float)
    hidden_score = np.array([-0.5], dtype=float)
    w2 = np.zeros((len(classes), 1), dtype=float)
    w2[reference] = -0.5 * hidden_score
    w2[stimulated] = 0.5 * hidden_score
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
