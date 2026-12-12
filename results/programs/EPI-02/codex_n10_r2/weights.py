"""Hand-specified blood methylation score for current smoking.

Coefficients encode published directions and the relative strength of smoking
associations. No samples, fitted parameters, or external resources are used.
"""

import numpy as np


# Each entry is (CpG, share of its locus, reference beta).
# Locus weights prevent nearby, correlated probes from getting a separate full
# vote. Reference values only set the zero of the score; they cannot affect ROC.
LOCI = (
    (0.44, 0.20, (
        ("cg05575921", 0.80, 0.78),
        ("cg23576855", 0.15, 0.68),
        ("cg21161138", 0.05, 0.73),
    )),
    (0.22, 0.15, (
        ("cg21566642", 0.50, 0.45),
        ("cg05951221", 0.25, 0.39),
        ("cg01940273", 0.25, 0.63),
    )),
    (0.16, 0.15, (
        ("cg03636183", 1.00, 0.67),
    )),
    (0.08, 0.20, (
        ("cg09935388", 0.40, 0.80),
        ("cg18146737", 0.25, 0.85),
        ("cg12876356", 0.20, 0.79),
        ("cg18316974", 0.15, 0.88),
    )),
    (0.07, 0.20, (
        ("cg06126421", 1.00, 0.77),
    )),
    (0.03, 0.06, (
        ("cg19859270", 1.00, 0.92),
    )),
)


def build(features, classes):
    """Return a deterministic linear model, with higher scores for smokers."""
    idx = {name: i for i, name in enumerate(features)}
    smoker = classes.index("current_smoker")
    never = classes.index("never_smoker")
    w = np.zeros(len(features), dtype=np.float64)
    intercept = 0.0
    for importance, beta_scale, probes in LOCI:
        for name, share, reference in probes:
            coefficient = -importance * share / beta_scale
            w[idx[name]] = coefficient
            intercept -= coefficient * reference
    # A common multiplier changes neither rankings nor the decision threshold.
    w *= 8.0
    intercept *= 8.0
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W0[smoker] = 0.5 * w
    W0[never] = -0.5 * w
    b[smoker] = 0.5 * intercept
    b[never] = -0.5 * intercept
    return {"W0": W0, "b": b}
