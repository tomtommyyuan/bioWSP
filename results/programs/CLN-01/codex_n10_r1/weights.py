"""Hand-specified risk score for the BRFSS diabetes/prediabetes label.

All coefficients are judgment-based constants; there is no estimation or data
access. ReLU hinges represent diminishing BMI effects and an age plateau.
"""

import numpy as np


def build(features, classes):
    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("diabetes")
    negative = classes.index("no_diabetes")
    if len(features) != 21 or len(classes) != 2 or positive == negative:
        raise ValueError("Expected the 21 BRFSS features and two classes")

    linear = np.zeros(len(features), dtype=float)
    intercept = -6.10
    hidden_weights = []
    hidden_biases = []
    hidden_outputs = []

    def add_linear(name, coefficient, center=0.0):
        nonlocal intercept
        linear[index[name]] += coefficient
        intercept -= coefficient * center

    def add_hinge(name, threshold, coefficient):
        row = np.zeros(len(features), dtype=float)
        row[index[name]] = 1.0
        hidden_weights.append(row)
        hidden_biases.append(-threshold)
        hidden_outputs.append(coefficient)

    # Strong metabolic correlates, with modest residual vascular associations.
    for name, coefficient in {
        "HighBP": 0.72,
        "HighChol": 0.55,
        "CholCheck": 0.95,
        "Smoker": 0.04,
        "Stroke": 0.12,
        "HeartDiseaseorAttack": 0.18,
        "PhysActivity": -0.10,
        "Fruits": -0.025,
        "Veggies": -0.05,
        "HvyAlcoholConsump": -0.65,
        "AnyHealthcare": 0.10,
        "NoDocbcCost": -0.07,
        "MentHlth": -0.005,
        "PhysHlth": -0.004,
        "DiffWalk": 0.22,
        "Sex": 0.25,
    }.items():
        add_linear(name, coefficient)

    # These small associations are conditional on the other survey answers.
    add_linear("Education", -0.03, 5.0)
    add_linear("Income", -0.035, 5.0)

    # BMI slopes: zero below 22, then 0.11, 0.05, and 0.02 per kg/m^2.
    add_hinge("BMI", 22.0, 0.11)
    add_hinge("BMI", 30.0, -0.06)
    add_hinge("BMI", 40.0, -0.03)

    # Age slopes per group: 0.22 through group 9, 0.06 through 11, then -0.08.
    add_linear("Age", 0.22, 1.0)
    add_hinge("Age", 9.0, -0.16)
    add_hinge("Age", 11.0, -0.14)

    # Poor health is less diabetes-specific than the preceding health changes.
    add_linear("GenHlth", 0.55, 1.0)
    add_hinge("GenHlth", 4.0, -0.25)

    w0 = np.zeros((2, len(features)), dtype=float)
    b = np.zeros(2, dtype=float)
    w0[positive] = linear
    b[positive] = intercept
    w1 = np.asarray(hidden_weights, dtype=float)
    b1 = np.asarray(hidden_biases, dtype=float)
    w2 = np.zeros((2, len(hidden_outputs)), dtype=float)
    w2[positive] = hidden_outputs
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
