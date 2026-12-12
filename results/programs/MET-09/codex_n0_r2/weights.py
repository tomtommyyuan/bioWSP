"""Deterministic, manually specified serum-metabolite scoring model.

These directions are biological hypotheses, not fitted associations. In
particular, circulating concentrations need not track concentrations in tumors.
"""

import numpy as np


# Signed contributions per standardized input unit, chosen by hand.
# Positive contributions increase the early_gastric_cancer logit.
_COEFFICIENTS = (
    ("Taurine", 0.45),
    ("Azelaic acid", -0.20),
    ("Phenylacetylglutamine", 0.10),
    ("Traumatic acid", -0.10),
    ("9,12,13-TODEA", 0.20),
    ("12-HETE", 0.40),
    ("Monoethylhexyl phthalic acid", 0.00),
    ("Hypoxanthine", -0.25),
    ("Sphingosine", -0.40),
    ("5'-Methylthioadenosine", 0.15),
    ("Glycyl-Phenylalanine", 0.10),
    ("Niacinamide", -0.30),
)

# Symmetric bounds in the supplied standardized coordinates. No quantities are
# estimated from participants, from a synthetic sample, or from evaluation.
_CAP = 2.0
_INTERCEPT = 0.0


def build(features, classes):
    """Return arrays implementing sum_i w_i * clip(x_i, -2, 2)."""
    expected = {name for name, _ in _COEFFICIENTS}
    if len(features) != len(expected) or set(features) != expected:
        raise ValueError("Expected exactly the twelve named serum metabolites")
    if len(classes) != 2 or set(classes) != {"other", "early_gastric_cancer"}:
        raise ValueError("Expected other and early_gastric_cancer classes")

    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("early_gastric_cancer")
    active = [(name, weight) for name, weight in _COEFFICIENTS if weight != 0.0]
    hidden = 2 * len(active)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)

    b[positive] = _INTERCEPT
    for j, (name, weight) in enumerate(active):
        k = index[name]
        lo, hi = 2 * j, 2 * j + 1

        # clip(x, -c, c) = -c + relu(x+c) - relu(x-c).
        W1[lo, k] = 1.0
        W1[hi, k] = 1.0
        b1[lo] = _CAP
        b1[hi] = -_CAP
        W2[positive, lo] = weight
        W2[positive, hi] = -weight
        b[positive] -= _CAP * weight

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
