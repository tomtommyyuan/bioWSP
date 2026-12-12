"""Hand-set, bounded evidence score for cancer-associated muscle wasting.

All coefficients below are biological priors on standardized concentrations.
There is no estimation, data access, or randomness in model construction.
"""

import numpy as np


# Coefficients are changes in the wasting-minus-not-wasting score per SD.
# Related metabolites share a modest total weight to limit double counting.
_EVIDENCE = (
    # Muscle turnover and muscle mass. The pi isomer partly controls for diet;
    # tau-methylhistidine is the isomer associated with myofibrillar breakdown.
    ("tau-Methylhistidine", 0.55),
    ("pi-Methylhistidine", -0.10),
    ("Creatine", 0.45),
    ("Creatinine", -0.55),
    # Amino-acid depletion from reduced intake and sustained catabolic demand.
    ("Histidine", -0.35),
    ("Glutamine", -0.30),
    ("Tryptophan", -0.30),
    ("Valine", -0.20),
    ("Leucine", -0.12),
    ("Isoleucine", -0.12),
    ("Alanine", -0.12),
    ("Threonine", -0.07),
    ("Lysine", -0.06),
    # Glycolysis/Cori cycling: weak evidence within an already-cancer cohort.
    ("Lactate", 0.22),
    ("Pyruvate", 0.05),
    # Negative energy balance and altered fatty-acid handling. These receive
    # small weights because cachexia does not consistently cause ketosis.
    ("3-Hydroxybutyrate", 0.12),
    ("Acetone", 0.06),
    ("Carnitine", -0.07),
    ("O-Acetylcarnitine", 0.07),
    # Weak support for inflammation-associated tryptophan catabolism.
    ("Quinolinate", 0.06),
)


def build(features, classes):
    """Return numpy weights for the specified linear-plus-ReLU architecture."""
    if len(features) != 63 or len(set(features)) != len(features):
        raise ValueError("Expected 63 distinct metabolite names")
    if len(classes) != 2 or set(classes) != {"not_wasting", "wasting"}:
        raise ValueError("Expected not_wasting and wasting classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("wasting")
    negative = classes.index("not_wasting")
    direction = np.zeros(2, dtype=np.float64)
    direction[positive] = 0.5
    direction[negative] = -0.5

    # clip(x, -cap, cap) = x - relu(x-cap) + relu(-x-cap).
    # Bounding each contribution protects against isolated extreme readings.
    cap = 2.5
    hidden_size = 2 * len(_EVIDENCE)
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    w1 = np.zeros((hidden_size, len(features)), dtype=np.float64)
    b1 = np.full(hidden_size, -cap, dtype=np.float64)
    w2 = np.zeros((2, hidden_size), dtype=np.float64)

    for k, (name, coefficient) in enumerate(_EVIDENCE):
        j = idx[name]
        contribution = direction * coefficient
        w0[:, j] = contribution
        w1[2 * k, j] = 1.0
        w1[2 * k + 1, j] = -1.0
        w2[:, 2 * k] = -contribution
        w2[:, 2 * k + 1] = contribution

    # Supplied class counts set only the intercept, never the ranking.
    prior_log_odds = np.log(31.0 / 16.0)
    return {
        "W0": w0,
        "b": direction * prior_log_odds,
        "W1": w1,
        "b1": b1,
        "W2": w2,
    }
