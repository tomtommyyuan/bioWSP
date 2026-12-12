"""A fixed, knowledge-based score; no parameters are learned or fitted."""

import numpy as np


# (feature name, supplied standardized median, hand-selected signed weight)
# Signs are biological hypotheses for circulating concentrations, not measured
# associations in this cohort. Smaller weights express weaker prior confidence.
_SPEC = (
    ("Taurine", -0.31, -0.40),
    ("Azelaic acid", 0.22, -0.20),
    ("Phenylacetylglutamine", 0.09, 0.15),
    ("Traumatic acid", -0.08, 0.10),
    ("9,12,13-TODEA", -0.43, 0.25),
    ("12-HETE", -0.45, 0.40),
    ("Monoethylhexyl phthalic acid", -0.24, 0.00),
    ("Hypoxanthine", -0.05, -0.25),
    ("Sphingosine", -0.32, -0.50),
    ("5'-Methylthioadenosine", 0.10, 0.35),
    ("Glycyl-Phenylalanine", -0.52, 0.15),
    ("Niacinamide", -0.17, -0.30),
)


def build(features, classes):
    """Return logits whose difference is sum(w * clip(x - median, -1.5, 1.5)).

    Each nonzero feature uses two ReLUs to cap its contribution. Class logits
    are symmetric, and both feature positions and class positions use names.
    """
    features = list(features)
    classes = list(classes)
    expected = {name for name, _, _ in _SPEC}
    if len(features) != len(expected) or set(features) != expected:
        raise ValueError("Expected exactly the 12 named serum metabolites")
    if len(classes) != 2 or set(classes) != {"other", "early_gastric_cancer"}:
        raise ValueError("Expected other and early_gastric_cancer classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("early_gastric_cancer")
    negative = classes.index("other")
    active = [(name, median, weight) for name, median, weight in _SPEC if weight]
    hidden = 2 * len(active)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)
    cap = 1.5

    for k, (name, median, weight) in enumerate(active):
        j = idx[name]
        upper, lower = 2 * k, 2 * k + 1

        # clip(z, -cap, cap) = z - relu(z-cap) + relu(-z-cap).
        W1[upper, j] = 1.0
        b1[upper] = -median - cap
        W1[lower, j] = -1.0
        b1[lower] = median - cap

        for row, sign in ((positive, 0.5), (negative, -0.5)):
            W0[row, j] = sign * weight
            b[row] -= sign * weight * median
            W2[row, upper] = -sign * weight
            W2[row, lower] = sign * weight

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
