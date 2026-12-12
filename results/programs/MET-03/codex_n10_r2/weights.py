import numpy as np


# Hand-set effects on standardized log concentration, with equal support
# from anaerobic glycolysis and adenine nucleotide breakdown. No fitting.
# Entries are (feature name, positive score weight, symmetric clipping limit).
MARKERS = (
    ("Lactic_acid", 3.00, 1.5),
    ("Hypoxanthine", 3.00, 2.0),
)


def build(features, classes):
    """Return a deterministic sum of bounded acute-exercise marker effects.

    The score is sum(weight * clip(x[feature], -limit, limit)). Two ReLU
    units per marker implement the clipping exactly; all other inputs have
    zero weight. No input values, files, or learned parameters are needed.
    """
    idx = {name: j for j, name in enumerate(features)}
    before = classes.index("before_exercise")
    after = classes.index("after_exercise")
    n = len(features)
    h = 2 * len(MARKERS)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((h, n), dtype=np.float64)
    b1 = np.zeros(h, dtype=np.float64)
    W2 = np.zeros((len(classes), h), dtype=np.float64)
    for k, (name, weight, limit) in enumerate(MARKERS):
        j = idx[name]
        # clip(z, -a, a) = z - relu(z - a) + relu(-z - a).
        W1[2 * k, j] = 1.0
        W1[2 * k + 1, j] = -1.0
        b1[2 * k:2 * k + 2] = -limit
        for row, sign in ((before, -0.5), (after, 0.5)):
            W0[row, j] = sign * weight
            W2[row, 2 * k] = -sign * weight
            W2[row, 2 * k + 1] = sign * weight
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
