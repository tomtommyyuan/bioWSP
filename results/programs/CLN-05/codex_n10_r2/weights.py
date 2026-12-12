import numpy as np


def build(features, classes):
    """Hand-written associations with prevalent, self-reported CHD or MI."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("chd_or_mi")
    negative = classes.index("no_chd_or_mi")
    if len(features) != 21 or len(classes) != 2 or positive == negative:
        raise ValueError("Unexpected feature or class schema")

    # Approximate conditional log odds, specified from epidemiology.
    effects = {
        "Diabetes_binary": 0.50,
        "HighBP": 0.70,
        "HighChol": 0.65,
        "CholCheck": 0.25,
        "BMI": -0.020,
        "Smoker": 0.35,
        "Stroke": 1.10,
        "PhysActivity": -0.12,
        "Fruits": -0.05,
        "Veggies": -0.05,
        "HvyAlcoholConsump": -0.25,
        "AnyHealthcare": 0.10,
        "NoDocbcCost": 0.15,
        "GenHlth": 0.52,
        "MentHlth": -0.004,
        "PhysHlth": 0.006,
        "DiffWalk": 0.25,
        "Sex": 0.75,
        "Age": 0.28,
        "Education": -0.03,
        "Income": -0.05,
    }
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    for name, effect in effects.items():
        W0[positive, idx[name]] = effect
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -7.10
    hidden_rows, hidden_biases, hidden_effects = [], [], []

    def hinge(name, threshold, effect):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-float(threshold))
        hidden_effects.append(float(effect))

    def piecewise(name, knots, values):
        slopes = np.diff(values) / np.diff(knots)
        W0[positive, idx[name]] = slopes[0]
        b[positive] += values[0] - slopes[0] * knots[0]
        for k, change in zip(knots[1:-1], np.diff(slopes)):
            if abs(change) > 1e-12:
                hinge(name, k, change)

    # Young adults have a low floor of reported disease; the increase is
    # steepest in middle age and becomes less steep in older survivors.
    age_values = np.array([
        0.72, 0.67, 0.82, 0.97, 1.22, 1.52, 1.87,
        2.20, 2.52, 2.79, 3.02, 3.22, 3.47,
    ])
    piecewise("Age", list(range(1, 14)), age_values)
    # The distinction between "very good" and "good" can carry more
    # disease information than the distinction between "fair" and "poor".
    piecewise("GenHlth", [1, 2, 3, 4, 5], [0.52, 0.85, 1.45, 2.05, 2.35])
    # After controlling for diagnoses and disability, avoid extrapolating
    # a small inverse BMI association indefinitely into extreme obesity.
    hinge("BMI", 40, 0.020)
    W0[positive, idx["PhysHlth"]] = 0.015
    hinge("PhysHlth", 10, -0.015)

    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[positive] = hidden_effects
    return {
        "W0": W0, "b": b,
        "W1": np.asarray(hidden_rows),
        "b1": np.asarray(hidden_biases), "W2": W2,
    }
