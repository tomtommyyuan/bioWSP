"""Hand-specified log-odds score for reported coronary disease or infarction.

These are epidemiological judgments, not estimates fitted to respondents.
The score describes prevalent, self-reported disease, not future event risk.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("chd_or_mi")
    coefficients = {
        "Diabetes_binary": 0.40,
        "HighBP": 0.58,
        "HighChol": 0.63,
        "CholCheck": 0.10,
        "BMI": -0.012,
        "Smoker": 0.40,
        "Stroke": 1.05,
        "PhysActivity": -0.10,
        "Fruits": -0.03,
        "Veggies": -0.04,
        "HvyAlcoholConsump": -0.30,
        "AnyHealthcare": 0.10,
        "NoDocbcCost": 0.10,
        "GenHlth": 0.55,
        "MentHlth": 0.001,
        "PhysHlth": 0.008,
        "DiffWalk": 0.28,
        "Sex": 0.75,
        "Age": 0.30,
        "Education": -0.03,
        "Income": -0.035,
    }
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[positive] = -8.0
    for name, value in coefficients.items():
        W0[positive, idx[name]] = value
    hidden_weights = []
    hidden_biases = []
    hidden_outputs = []

    def hinge(name, direction, knot, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = direction
        hidden_weights.append(row)
        hidden_biases.append(-direction * knot)
        hidden_outputs.append(coefficient)

    # Very young groups have similarly low prevalence of reported disease.
    hinge("Age", -1.0, 3.0, 0.30)
    # Low weight can reflect frailty or illness; the small inverse residual
    # BMI association should not extrapolate indefinitely into severe obesity.
    hinge("BMI", -1.0, 20.0, 0.028)
    hinge("BMI", 1.0, 35.0, 0.012)

    W1 = np.asarray(hidden_weights, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_weights)), dtype=np.float64)
    W2[positive] = hidden_outputs
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
