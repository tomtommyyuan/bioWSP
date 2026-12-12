"""Hand-written six-metabolite exercise score; no fitting or data access.

The score is a weighted sum of standardized metabolites clipped to [-1.5, 1.5].
All coefficients and clipping limits are hand-specified constants.
"""

import numpy as np


# Coefficients express confidence and relative importance per standardized input.
# Each tuple is (metabolite name, coefficient). Values are biological judgments.
MARKERS = (
    ("Lactic_acid", 3.0),
    ("Lactoyl_Phenylalanine", 1.0),
    ("Hypoxanthine", 1.5),
    ("Pyruvic_acid", 0.75),
    ("Succinic_acid", 0.75),
    ("CAR_2:0", 0.75),
)
CLIP_LIMIT = 1.5


def build(features, classes):
    """Compile the fixed score into the specified linear-plus-ReLU model."""
    idx = {name: i for i, name in enumerate(features)}
    after = classes.index("after_exercise")
    before = classes.index("before_exercise")
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    w1 = np.zeros((2 * len(MARKERS), len(features)), dtype=np.float64)
    b1 = np.full(2 * len(MARKERS), -CLIP_LIMIT, dtype=np.float64)
    w2 = np.zeros((len(classes), 2 * len(MARKERS)), dtype=np.float64)
    for k, (name, coefficient) in enumerate(MARKERS):
        j = idx[name]
        # clip(x,-c,c) = x + relu(-x-c) - relu(x-c).
        w0[after, j] = coefficient / 2.0
        w0[before, j] = -coefficient / 2.0
        w1[2 * k, j] = -1.0
        w1[2 * k + 1, j] = 1.0
        w2[after, 2 * k] = coefficient / 2.0
        w2[before, 2 * k] = -coefficient / 2.0
        w2[after, 2 * k + 1] = -coefficient / 2.0
        w2[before, 2 * k + 1] = coefficient / 2.0
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
