import numpy as np


# Signed contributions per standardized input unit, specified from physiology.
# Positive means more evidence of wasting; omitted metabolites have zero weight.
# Correlated members of a pathway share a modest total weight.
_EFFECTS = (
    # Muscle turnover and muscle mass. tau is 3-methylhistidine; pi is
    # 1-methylhistidine, which is more strongly influenced by dietary meat.
    ("tau-Methylhistidine", 0.42),
    ("Creatinine", -0.32),
    ("Creatine", 0.14),
    ("pi-Methylhistidine", -0.05),
    # Substrate depletion and inflammation-associated amino acid changes.
    ("Glutamine", -0.28),
    ("Histidine", -0.22),
    ("Tryptophan", -0.18),
    ("Alanine", -0.12),
    ("Glycine", -0.06),
    ("Threonine", -0.05),
    # BCAAs can also rise during proteolysis, so their weights are small.
    ("Valine", -0.10),
    ("Leucine", -0.10),
    ("Isoleucine", -0.10),
    # Ketogenesis and altered fatty acid handling during energy deficit.
    ("3-Hydroxybutyrate", 0.24),
    ("Acetone", 0.12),
    ("O-Acetylcarnitine", 0.08),
    ("Carnitine", -0.06),
    # Increased glycolytic demand, Cori cycling, and ATP turnover.
    ("Lactate", 0.16),
    ("Pyruvate", 0.04),
    ("Hypoxanthine", 0.06),
)

_LIMIT = 2.5
# Approximate log(31 / 16), using only the class counts supplied in TASK.md.
# This shifts the decision threshold, not the ranking; it is not calibration.
_BIAS = 0.66


def build(features, classes):
    """Compile a fixed, bounded physiological score into the specified network.

    score = 0.66 + sum(weight[name] * clip(x[name], -2.5, 2.5)).
    No data access, random state, training, or fitted parameters are involved.
    """
    features = tuple(features)
    classes = tuple(classes)
    if len(set(features)) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"not_wasting", "wasting"}:
        raise ValueError("Expected the not_wasting and wasting classes")

    index = {name: i for i, name in enumerate(features)}
    missing = [name for name, _ in _EFFECTS if name not in index]
    if missing:
        raise ValueError("Missing required metabolites: " + ", ".join(missing))

    n_features = len(features)
    n_hidden = 2 * len(_EFFECTS)
    W0 = np.zeros((2, n_features), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((n_hidden, n_features), dtype=np.float64)
    b1 = np.full(n_hidden, -_LIMIT, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)

    positive = classes.index("wasting")
    negative = classes.index("not_wasting")
    b[positive] = _BIAS / 2.0
    b[negative] = -_BIAS / 2.0

    for j, (name, weight) in enumerate(_EFFECTS):
        column = index[name]
        upper = 2 * j
        lower = upper + 1
        W1[upper, column] = 1.0
        W1[lower, column] = -1.0

        # clip(x, -L, L) = x - relu(x - L) + relu(-x - L).
        # Symmetric class rows make their difference equal the intended score.
        for row, direction in ((positive, 0.5), (negative, -0.5)):
            coefficient = direction * weight
            W0[row, column] = coefficient
            W2[row, upper] = -coefficient
            W2[row, lower] = coefficient

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
