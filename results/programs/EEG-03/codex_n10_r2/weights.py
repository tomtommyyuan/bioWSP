"""Hand-set contralateral sensorimotor desynchronisation model."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    score = np.zeros(len(features), dtype=np.float64)
    hidden = []
    hidden_bias = []
    hidden_score = []
    # Negative left-minus-right power supports right-hand imagery.
    for band, band_weight in (("mu", 0.65), ("beta", 0.35)):
        for left, right, site_weight in (
            ("FC3", "FC4", 0.15),
            ("C3", "C4", 0.60),
            ("CP3", "CP4", 0.25),
        ):
            weight = -band_weight * site_weight
            unit = np.zeros(len(features), dtype=np.float64)
            # Shrink the noisy two-second baseline correction by one half
            # before bounding evidence from each electrode pair.
            unit[idx[f"{band}_{left}_minus_{right}_db"]] = 0.5
            unit[idx[f"{band}_{left}_minus_{right}_erd_db"]] = 0.5
            score += weight * unit
            hidden.extend((unit, -unit))
            hidden_bias.extend((-4.0, -4.0))
            hidden_score.extend((-weight, weight))
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[classes.index("right_fist")] = 0.5 * score
    W0[classes.index("left_fist")] = -0.5 * score
    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[classes.index("right_fist")] = 0.5 * np.asarray(hidden_score)
    W2[classes.index("left_fist")] = -0.5 * np.asarray(hidden_score)
    return {
        "W0": W0,
        "b": np.zeros(len(classes), dtype=np.float64),
        "W1": np.asarray(hidden),
        "b1": np.asarray(hidden_bias),
        "W2": W2,
    }
