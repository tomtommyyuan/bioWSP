import numpy as np


# (feature, signed contribution per standardized unit, saturation magnitude).
# These are physiological priors, chosen by hand without sample-level data.
# All unlisted metabolites receive exactly zero weight.
_MARKERS = (
    # Rapid glycolytic response and its exercise-induced conjugate.
    ("Lactoyl_Phenylalanine", 2.70, 1.80),
    ("Lactic_acid", 2.40, 1.75),
    ("Pyruvic_acid", 0.75, 2.00),
    # ATP breakdown provides evidence beyond the lactate-related pathway.
    ("Hypoxanthine", 1.60, 2.00),
    ("Inosine", 0.45, 2.00),
    ("Xanthine", 0.40, 2.00),
    # Increased circulating TCA intermediates during intense work.
    ("Succinic_acid", 1.50, 2.00),
    ("Malic_acid", 0.60, 2.00),
    ("Fumaric_acid", 0.50, 2.00),
    ("alpha-Ketoglutaric_acid", 0.30, 2.00),
    ("Cis-Aconitic_acid", 0.20, 2.00),
    ("Citric_acid", 0.10, 2.00),
    # Acetyl-group buffering and weaker supporting metabolic responses.
    ("CAR_2:0", 0.75, 2.00),
    ("CAR_3:0", 0.15, 2.00),
    ("Alanine", 0.30, 2.00),
    ("2-Hydroxybutyric_acid", 0.25, 2.00),
    ("Uridine", 0.15, 2.00),
    # Small counterweights: uptake/transamination and carnitine acylation.
    # Whole-blood behavior is less certain, so these have little influence.
    ("Glutamate", -0.15, 2.00),
    ("Carnitine", -0.10, 2.00),
)


def build(features, classes):
    """Construct a deterministic, hand-specified, bounded additive score.

    The after-minus-before score is sum(w * clip(x_j, -cap, cap)).
    Inputs are already standardized; no further concentration transform is used.
    This function performs no fitting, I/O, randomness, or process creation.
    """
    features = list(features)
    classes = list(classes)
    if len(features) != 165 or len(set(features)) != len(features):
        raise ValueError("Expected 165 distinct feature names")
    if len(classes) != 2 or set(classes) != {"before_exercise", "after_exercise"}:
        raise ValueError("Expected before_exercise and after_exercise classes")

    idx = {name: j for j, name in enumerate(features)}
    missing = [name for name, _, _ in _MARKERS if name not in idx]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    before = classes.index("before_exercise")
    after = classes.index("after_exercise")
    hidden = 2 * len(_MARKERS)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)

    for k, (name, weight, cap) in enumerate(_MARKERS):
        j = idx[name]
        upper, lower = 2 * k, 2 * k + 1
        # clip(x, -cap, cap) = x - relu(x-cap) + relu(-x-cap).
        W0[after, j] = 0.5 * weight
        W0[before, j] = -0.5 * weight
        W1[upper, j] = 1.0
        W1[lower, j] = -1.0
        b1[upper] = -cap
        b1[lower] = -cap
        W2[after, upper] = -0.5 * weight
        W2[after, lower] = 0.5 * weight
        W2[before, upper] = 0.5 * weight
        W2[before, lower] = -0.5 * weight

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
