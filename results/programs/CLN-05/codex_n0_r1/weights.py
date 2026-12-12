"""Hand-written score for prevalent, self-reported coronary disease / MI.

All coefficients are fixed judgments, not estimates from observations.
The hidden layer implements continuous piecewise-linear effects and two
small, explicitly specified interactions.  Only score ordering is intended
to be reliable; the intercept is not a fitted prevalence calibration.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    neg = classes.index("no_chd_or_mi")
    pos = classes.index("chd_or_mi")
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -3.85
    hidden_rows = []
    hidden_biases = []
    hidden_weights = []

    def add_linear(name, coefficient, reference=0.0):
        nonlocal intercept
        linear[idx[name]] += coefficient
        intercept -= coefficient * reference

    def add_relu(terms, bias, coefficient):
        row = np.zeros(n, dtype=np.float64)
        for name, weight in terms.items():
            row[idx[name]] = weight
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_weights.append(coefficient)

    def add_curve(name, knots, values):
        """Encode the given hand-set curve using changes in its slope."""
        nonlocal intercept
        slope = (values[1] - values[0]) / (knots[1] - knots[0])
        add_linear(name, slope, knots[0])
        intercept += values[0]
        for i in range(1, len(knots) - 1):
            next_slope = (values[i + 1] - values[i]) / (knots[i + 1] - knots[i])
            change = next_slope - slope
            if abs(change) > 1e-12:
                add_relu({name: 1.0}, -knots[i], change)
            slope = next_slope

    # Conditional associations: diabetes and BP are partly represented again
    # by general health, functional limitations, and other vascular diagnoses.
    binary_effects = {
        "Diabetes_binary": 0.34,
        "HighBP": 0.48,
        "HighChol": 0.55,
        "CholCheck": 0.18,
        "Smoker": 0.39,
        "Stroke": 0.90,
        "PhysActivity": -0.12,
        "Fruits": -0.02,
        "Veggies": -0.04,
        "HvyAlcoholConsump": -0.23,
        "AnyHealthcare": 0.08,
        "NoDocbcCost": 0.13,
        "DiffWalk": 0.22,
        "Sex": 0.68,
    }
    for name, coefficient in binary_effects.items():
        add_linear(name, coefficient)

    # The age codes have unequal widths; age 13 is an open-ended category.
    # These are relative contributions, anchored at age group 9 (60--64).
    add_curve(
        "Age",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [-2.70, -2.30, -1.95, -1.60, -1.24, -0.89, -0.57,
         -0.28, 0.0, 0.25, 0.47, 0.66, 0.82],
    )

    # General health is also a consequence of existing coronary disease.
    add_curve("GenHlth", [1, 2, 3, 4, 5], [-1.05, -0.55, 0.0, 0.50, 0.90])

    # Weak residual BMI association once BP, diabetes, and health are known.
    # The central slope flattens at 35; very low/high BMI adds a small penalty.
    add_linear("BMI", -0.008, 27.0)
    add_relu({"BMI": 1.0}, -35.0, 0.008)
    add_relu({"BMI": -1.0}, 20.0, 0.020)
    add_relu({"BMI": 1.0}, -45.0, 0.003)

    # Health-day counts overlap heavily with general health and walking.
    add_linear("PhysHlth", 0.010)
    add_relu({"PhysHlth": 1.0}, -10.0, -0.006)
    add_linear("MentHlth", -0.002)
    add_relu({"MentHlth": 1.0}, -20.0, 0.002)

    # Coarse socioeconomic gradients receive deliberately modest weights.
    add_linear("Education", -0.025, 5.0)
    add_linear("Income", -0.045, 6.0)

    # Male excess narrows slightly after age 65.  On the specified domains,
    # this hinge is max(age - 10, 0) for men and zero for women.
    add_relu({"Age": 1.0, "Sex": 3.0}, -13.0, -0.040)

    # Diabetes carries slightly more relative coronary risk in women.
    # With binary inputs this is exactly diabetes * (1 - sex).
    add_relu({"Diabetes_binary": 1.0, "Sex": -1.0}, 0.0, 0.080)

    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w0[pos] = linear
    b[pos] = intercept
    w2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    w2[pos] = np.asarray(hidden_weights, dtype=np.float64)
    # The negative-class logit stays zero, so the positive logit is the score.
    assert neg != pos
    return {
        "W0": w0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
