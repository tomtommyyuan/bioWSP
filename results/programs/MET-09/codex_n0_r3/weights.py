import numpy as np


# Biological priors, fixed by hand. These are not fitted effect sizes.
_COEFFICIENTS = {
    "Taurine": 0.70,
    "Azelaic acid": -0.40,
    "Phenylacetylglutamine": 0.10,
    "Traumatic acid": 0.10,
    "9,12,13-TODEA": 0.45,
    "12-HETE": 0.75,
    "Monoethylhexyl phthalic acid": 0.00,
    "Hypoxanthine": -0.55,
    "Sphingosine": 0.50,
    "5'-Methylthioadenosine": -0.25,
    "Glycyl-Phenylalanine": 0.20,
    "Niacinamide": -0.55,
}


def build(features, classes):
    """Return a deterministic, bounded additive score using hand-set priors.

    The early-minus-other logit is sum_j a_j * clip(x_j, -2, 2).
    The clipping is represented exactly with the permitted ReLU layer.
    """
    features = list(features)
    classes = list(classes)
    if len(features) != len(_COEFFICIENTS) or set(features) != set(_COEFFICIENTS):
        raise ValueError("Expected exactly the twelve named serum metabolites")
    if len(classes) != 2 or set(classes) != {"other", "early_gastric_cancer"}:
        raise ValueError("Expected other and early_gastric_cancer")

    coefficients = np.array([_COEFFICIENTS[name] for name in features], dtype=np.float64)
    active = np.flatnonzero(coefficients)
    n_hidden = 2 * len(active)
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.full(n_hidden, -2.0, dtype=np.float64)
    hidden_score = np.zeros(n_hidden, dtype=np.float64)

    for k, j in enumerate(active):
        # clip(x, -2, 2) = x - relu(x - 2) + relu(-x - 2).
        W1[2 * k, j] = 1.0
        W1[2 * k + 1, j] = -1.0
        hidden_score[2 * k] = -coefficients[j]
        hidden_score[2 * k + 1] = coefficients[j]

    polarity = np.array(
        [0.5 if name == "early_gastric_cancer" else -0.5 for name in classes],
        dtype=np.float64,
    )
    return {
        "W0": polarity[:, None] * coefficients[None, :],
        "b": np.zeros(2, dtype=np.float64),
        "W1": W1,
        "b1": b1,
        "W2": polarity[:, None] * hidden_score[None, :],
    }
