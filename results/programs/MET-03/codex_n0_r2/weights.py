"""Hand-set acute-exercise classifier; no training or data-dependent fitting.

All inputs are the standardized log2 concentrations specified in TASK.md.
The hidden layer implements soft clipping of individual biological signals.
"""

import numpy as np


# (feature, score coefficient, lower bend, upper bend).
# Coefficients express physiological confidence on the supplied standardized
# scale, not coefficients per micromole/litre. All unlisted inputs have weight 0.
_MARKERS = (
    # Immediate anaerobic glycolysis and its circulating conjugate.
    ("Lactic_acid", 3.20, -1.10, 1.20),
    ("Lactoyl_Phenylalanine", 2.15, -1.50, 1.50),
    # ATP breakdown and acid-associated muscle succinate release.
    ("Hypoxanthine", 1.50, -1.60, 1.80),
    ("Succinic_acid", 1.15, -1.60, 1.70),
    # Supporting glycolytic and TCA-cycle signals; avoid giving correlated
    # metabolites the same combined influence as the main exercise markers.
    ("Pyruvic_acid", 0.65, -1.50, 1.50),
    ("Fumaric_acid", 0.55, -1.60, 1.60),
    ("Malic_acid", 0.45, -1.50, 1.80),
    ("alpha-Ketoglutaric_acid", 0.30, -1.60, 1.80),
    ("Cis-Aconitic_acid", 0.15, -1.60, 1.80),
    ("Citric_acid", 0.10, -1.60, 1.80),
    # Additional nucleotide turnover; smaller weights reflect timing and
    # baseline variability, and incomplete quantification for inosine.
    ("Xanthine", 0.40, -1.60, 1.80),
    ("Inosine", 0.35, -1.60, 1.80),
    ("Uridine", 0.20, -1.60, 1.80),
    # Weak support from pyruvate transamination and reduced alpha-ketobutyrate.
    ("Alanine", 0.20, -1.60, 1.80),
    ("2-Hydroxybutyric_acid", 0.15, -1.60, 1.80),
)

# Standard deviations in doublings, supplied in TASK.md. This contrast is the
# centered log2(acetylcarnitine / free carnitine), divided by 0.66. It reduces
# dependence on the individual's baseline carnitine pool.
_CARNITINE_SCALE_RATIO = 0.37 / 0.66
_CARNITINE_WEIGHT = 0.85
_CARNITINE_LOWER = -1.60
_CARNITINE_UPPER = 1.80

# Keep some ranking information beyond the bends, with only 10% of the central
# slope. In particular, very low lactate measurements cannot dominate without
# bound at their original slope. At zero every term contributes exactly zero.
_TAIL_SLOPE = 0.10


def build(features, classes):
    """Return deterministic numpy weights, aligned by feature and class name."""
    if len(features) != 165 or len(set(features)) != 165:
        raise ValueError("Expected 165 unique metabolite names")
    if len(classes) != 2 or set(classes) != {
        "before_exercise", "after_exercise"
    }:
        raise ValueError("Expected before_exercise and after_exercise classes")

    idx = {name: i for i, name in enumerate(features)}
    before = classes.index("before_exercise")
    after = classes.index("after_exercise")

    terms = []
    for name, coefficient, lower, upper in _MARKERS:
        direction = np.zeros(len(features), dtype=np.float64)
        direction[idx[name]] = 1.0
        terms.append((direction, coefficient, lower, upper))

    direction = np.zeros(len(features), dtype=np.float64)
    direction[idx["CAR_2:0"]] = 1.0
    direction[idx["Carnitine"]] = -_CARNITINE_SCALE_RATIO
    terms.append((direction, _CARNITINE_WEIGHT,
                  _CARNITINE_LOWER, _CARNITINE_UPPER))

    hidden_size = 2 * len(terms)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden_size, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden_size, dtype=np.float64)
    W2 = np.zeros((2, hidden_size), dtype=np.float64)

    # For z = direction @ x, implement
    # g(z) = z + 0.9 relu(lower - z) - 0.9 relu(z - upper).
    # The final score is sum(coefficient * g(z)). Splitting it evenly
    # across the two logits makes logits[after] - logits[before] that score.
    for term_index, (direction, coefficient, lower, upper) in enumerate(terms):
        lo = 2 * term_index
        hi = lo + 1
        W0[after] += 0.5 * coefficient * direction
        W0[before] -= 0.5 * coefficient * direction
        W1[lo] = -direction
        W1[hi] = direction
        b1[lo] = lower
        b1[hi] = -upper
        correction = 0.5 * coefficient * (1.0 - _TAIL_SLOPE)
        W2[after, lo] = correction
        W2[before, lo] = -correction
        W2[after, hi] = -correction
        W2[before, hi] = correction

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
