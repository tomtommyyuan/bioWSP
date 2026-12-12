"""Hand-written contralateral sensorimotor rhythm classifier.

Mix imagery power asymmetry with its change from rest, emphasizing mu and
the central hand areas. All coefficients are fixed physiological heuristics.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    score = np.zeros(len(features), dtype=float)

    # Imagining the right hand suppresses rhythms over the left hemisphere:
    # left-minus-right ERD is negative, hence negative coefficients below.
    spatial = {"FC3_minus_FC4": 0.15, "C3_minus_C4": 0.60,
               "CP3_minus_CP4": 0.25}
    for band, strength in (("mu", 0.65), ("beta", 0.35)):
        for pair, importance in spatial.items():
            # Equal evidence from imagery power and baseline-relative change.
            # This is equivalent to subtracting half the rest asymmetry.
            for suffix in ("db", "erd_db"):
                score[idx[f"{band}_{pair}_{suffix}"]] = -0.5 * strength * importance
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    W0[classes.index("right_fist")] = score / 2.0
    W0[classes.index("left_fist")] = -score / 2.0
    # No intercept: symmetric decisions suit the balanced-accuracy objective.
    return {"W0": W0, "b": np.zeros(len(classes), dtype=float)}
