import numpy as np


# (CpG, approximate never-smoking reference beta, characteristic smoking
# decrease, share of evidence). These are hand-chosen biological anchors,
# not empirical group means or fitted coefficients.
_SITES = (
    ("cg05575921", 0.86, 0.16, 0.500),  # AHRR
    ("cg21566642", 0.53, 0.12, 0.125),  # 2q37.1
    ("cg05951221", 0.47, 0.12, 0.050),  # 2q37.1
    ("cg01940273", 0.69, 0.12, 0.075),  # 2q37.1
    ("cg03636183", 0.74, 0.12, 0.250),  # F2RL3
)


def build(features, classes):
    """Return a linear, hand-written smoking score in the requested order.

    Evidence is sum(share * (reference - beta) / decrease).
    The current-smoker logit is 5 * (evidence - 0.4); the never-smoker
    logit is zero. There is no hidden layer, fitting, I/O, or randomness.
    """
    idx = {feature: i for i, feature in enumerate(features)}
    current = classes.index("current_smoker")
    classes.index("never_smoker")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    scale, threshold = 5.0, 0.4
    b[current] = -scale * threshold
    for site, reference, decrease, share in _SITES:
        coefficient = -scale * share / decrease
        W0[current, idx[site]] = coefficient
        b[current] -= coefficient * reference
    return {"W0": W0, "b": b}
