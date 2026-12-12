import numpy as np


# Coefficients express physiological priors on the supplied standardized logs.
# Unlisted metabolites deliberately receive zero weight.
COEFFICIENTS = {
    "Lactic_acid": 2.0,
    "Lactoyl_Phenylalanine": 0.25,
    "Hypoxanthine": 2.0,
    "Succinic_acid": 1.0,
    "CAR_2:0": 0.5,
    "Xanthine": 0.5,
    "Pyruvic_acid": 0.5,
    "Fumaric_acid": 0.25,
    "Malic_acid": 0.25,
    "Inosine": 0.25,
}

# Known log2 standard deviations, supplied in TASK.md, undo each scale
# when expressing a marker relative to a common amino-acid concentration.
SCALES = {
    "Lactic_acid": 2.33,
    "Lactoyl_Phenylalanine": 1.38,
    "Hypoxanthine": 0.91,
    "Succinic_acid": 0.75,
    "CAR_2:0": 0.66,
    "Xanthine": 1.04,
    "Pyruvic_acid": 1.49,
    "Fumaric_acid": 0.82,
    "Malic_acid": 1.37,
    "Inosine": 1.14,
}
REFERENCE_SCALES = {
    "Phenylalanine": 0.35,
    "Valine": 0.38,
    "Leucine": 0.42,
    "Tyrosine": 0.51,
    "Tryptophan": 0.38,
}

# Above about 8 mmol/L, more lactate adds little evidence of exercise.
# A bounded contribution also limits unrelated individual extremes.
LIMITS = {name: (-2.0, 2.0) for name in COEFFICIENTS}
LIMITS["Lactic_acid"] = (-2.0, 0.5)
LIMITS["CAR_2:0"] = (-2.0, 1.5)


def build(features, classes):
    """Construct a deterministic, manually specified exercise score."""
    idx = {name: i for i, name in enumerate(features)}
    before = classes.index("before_exercise")
    after = classes.index("after_exercise")
    w = np.zeros(len(features), dtype=np.float64)
    reference = np.zeros(len(features), dtype=np.float64)
    for name, scale in REFERENCE_SCALES.items():
        reference[idx[name]] = scale / len(REFERENCE_SCALES)
    projections = {}
    for name, coefficient in COEFFICIENTS.items():
        projection = -reference / SCALES[name]
        projection[idx[name]] += 1.0
        projections[name] = projection
        w += coefficient * projection
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[after] = 0.5 * w
    W0[before] = -0.5 * w
    # clip(x, lo, hi) = x + relu(lo - x) - relu(x - hi).
    hidden = 2 * len(COEFFICIENTS)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((len(classes), hidden), dtype=np.float64)
    for k, (name, coefficient) in enumerate(COEFFICIENTS.items()):
        lo, hi = LIMITS[name]
        W1[2 * k] = -projections[name]
        b1[2 * k] = lo
        W1[2 * k + 1] = projections[name]
        b1[2 * k + 1] = -hi
        W2[after, 2 * k] = 0.5 * coefficient
        W2[before, 2 * k] = -0.5 * coefficient
        W2[after, 2 * k + 1] = -0.5 * coefficient
        W2[before, 2 * k + 1] = 0.5 * coefficient
    return {
        "W0": W0,
        "b": np.zeros(len(classes), dtype=np.float64),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
