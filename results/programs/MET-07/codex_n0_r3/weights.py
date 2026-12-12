"""Hand-specified serum cachexia score; no learned parameters or data access."""

import numpy as np


# Coefficients apply to standardized log concentrations. Related metabolites
# share a modest weight budget rather than each counting as independent evidence.
# These are biological hypotheses, not estimated effect sizes.
_COEFFICIENTS = {
    # Myofibrillar turnover and the circulating creatine/creatinine balance.
    # tau (3-methylhistidine) is the myofibrillar marker; pi is not interchangeable.
    "tau-Methylhistidine": 0.55,
    "Creatine": 0.30,
    "Creatinine": -0.40,
    # A small dietary counterweight: both methylhistidines can reflect meat intake.
    "pi-Methylhistidine": -0.10,
    # Depleted amino-acid pools under inflammation and sustained catabolism.
    "Histidine": -0.35,
    "Glutamine": -0.30,
    "Tryptophan": -0.30,
    "Alanine": -0.18,
    # BCAA concentrations can also rise during proteolysis/insulin resistance,
    # so depletion of this correlated group receives only a moderate total weight.
    "Valine": -0.18,
    "Leucine": -0.12,
    "Isoleucine": -0.12,
    "Threonine": -0.08,
    "Lysine": -0.06,
    # Energy stress: increased glycolytic recycling and fatty-acid use.
    "Lactate": 0.25,
    "3-Hydroxybutyrate": 0.16,
    "Acetone": 0.08,
    "O-Acetylcarnitine": 0.08,
    # Weak supporting evidence from tryptophan and purine catabolism.
    "Quinolinate": 0.10,
    "Hypoxanthine": 0.08,
}

_CLIP = 2.5


def build(features, classes):
    """Return symmetric two-class logits for a bounded additive score.

    score = log(31 / 16) + sum(weight * clip(x, -2.5, 2.5))

    The intercept uses only the supplied class counts and does not affect AUROC.
    The ReLU layer implements clipping exactly, with two units per selected input.
    """
    if len(features) != 63 or len(set(features)) != 63:
        raise ValueError("Expected 63 distinct metabolite names")
    if len(classes) != 2 or set(classes) != {"not_wasting", "wasting"}:
        raise ValueError("Expected the not_wasting and wasting classes")

    idx = {name: i for i, name in enumerate(features)}
    missing = set(_COEFFICIENTS).difference(idx)
    if missing:
        raise ValueError("Missing metabolites: " + ", ".join(sorted(missing)))

    positive = classes.index("wasting")
    negative = classes.index("not_wasting")
    n_hidden = 2 * len(_COEFFICIENTS)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.full(n_hidden, -_CLIP, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)

    prior = np.log(31.0 / 16.0)
    b[positive] = 0.5 * prior
    b[negative] = -0.5 * prior

    for j, (name, weight) in enumerate(_COEFFICIENTS.items()):
        k = idx[name]
        W0[positive, k] = 0.5 * weight
        W0[negative, k] = -0.5 * weight

        # clip(x, -c, c) = x - relu(x-c) + relu(-x-c).
        upper, lower = 2 * j, 2 * j + 1
        W1[upper, k] = 1.0
        W1[lower, k] = -1.0
        W2[positive, upper] = -0.5 * weight
        W2[positive, lower] = 0.5 * weight
        W2[negative, upper] = 0.5 * weight
        W2[negative, lower] = -0.5 * weight

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
