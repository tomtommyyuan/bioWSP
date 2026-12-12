"""Hand-specified ranking of self-reported coronary disease or heart attack.

All coefficients and spline knots are epidemiologic judgments, not estimates
from respondent data.  The score concerns prevalent reported disease.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("chd_or_mi")
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)

    # Approximate conditional log-odds contributions: most of the association
    # of obesity, exercise and diet is already represented by diagnoses and
    # current health.  Lifetime smoking is weaker than current smoking.
    coefficients = {
        "Diabetes_binary": 0.28,
        "HighBP": 0.52,
        "HighChol": 0.58,
        "CholCheck": 0.08,
        "BMI": -0.015,
        "Smoker": 0.35,
        "Stroke": 0.95,
        "PhysActivity": -0.05,
        "Fruits": 0.0,
        "Veggies": 0.0,
        "HvyAlcoholConsump": -0.24,
        "AnyHealthcare": 0.06,
        "NoDocbcCost": 0.20,
        "GenHlth": 0.55,
        "MentHlth": -0.003,
        "PhysHlth": 0.006,
        "DiffWalk": 0.24,
        "Sex": 0.74,
        "Age": 0.27,
        "Education": -0.03,
        "Income": -0.045,
    }
    for name, value in coefficients.items():
        w0[positive, idx[name]] = value
    bias[positive] = -7.40

    hidden_rows, hidden_biases, output_weights = [], [], []

    def unit(terms, offset, weight):
        row = np.zeros(len(features), dtype=float)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(float(offset))
        output_weights.append(float(weight))

    def hinge(name, knot, weight):
        unit({name: 1.0}, -float(knot), weight)

    # Prevalence rises with age, with a shallower rise in the oldest survivors.
    hinge("Age", 10, -0.04)
    # General health is a strong marker of established disease; distinguish
    # fair/poor health without allowing the final category to dominate.
    hinge("GenHlth", 4, -0.15)
    # Conditional on diagnoses and health, low BMI can mark disease-associated
    # weight loss.  Attenuate this small association at high BMI.
    hinge("BMI", 30, 0.010)
    hinge("BMI", 45, 0.005)
    # The first unhealthy days carry more information than another day in an
    # already very unhealthy month.
    hinge("PhysHlth", 10, -0.003)

    w2 = np.zeros((len(classes), len(hidden_rows)), dtype=float)
    w2[positive] = output_weights
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden_rows),
        "b1": np.asarray(hidden_biases),
        "W2": w2,
    }
