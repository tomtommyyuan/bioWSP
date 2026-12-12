"""Hand-specified additive model for reported diabetes or prediabetes.

All coefficients and spline values are fixed judgments, without fitting.
The ReLU layer represents continuous piecewise-linear feature effects.
"""

import numpy as np


def build(features, classes):
    required = (
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
        "Income",
    )
    if len(features) != len(required) or set(features) != set(required):
        raise ValueError("Expected the 21 BRFSS health-indicator features")
    if len(classes) != 2 or set(classes) != {"no_diabetes", "diabetes"}:
        raise ValueError("Expected no_diabetes and diabetes classes")

    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("diabetes")
    direct = np.zeros(len(features), dtype=np.float64)
    # Reference: female, age 55-59, BMI 27, good general health, education 5,
    # income 5, with screening, coverage, exercise, daily fruit/vegetables,
    # and none of the reported conditions. This offset is not calibrated.
    intercept = -2.75
    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []

    def linear(name, coefficient, reference=0.0):
        nonlocal intercept
        direct[index[name]] += coefficient
        intercept -= coefficient * reference

    def hinge(name, knot, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        row[index[name]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-float(knot))
        hidden_outputs.append(float(coefficient))

    def ordinal(name, values, reference):
        """Exactly interpolate a hand-written table on integer categories."""
        nonlocal intercept
        slopes = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        linear(name, slopes[0], 1.0)
        intercept += values[0] - values[reference - 1]
        for category in range(2, len(values)):
            change = slopes[category - 1] - slopes[category - 2]
            if abs(change) > 1e-12:
                hinge(name, category, change)

    # Conditional associations: these are smaller than marginal risk ratios
    # because obesity, hypertension, lipids, and poor health overlap.
    coefficients = {
        "HighBP": 0.75,
        "HighChol": 0.57,
        "CholCheck": 1.05,
        "Smoker": 0.02,
        "Stroke": 0.12,
        "HeartDiseaseorAttack": 0.18,
        "PhysActivity": -0.09,
        "Fruits": -0.025,
        "Veggies": -0.04,
        "HvyAlcoholConsump": -0.65,
        "AnyHealthcare": 0.08,
        "NoDocbcCost": -0.04,
        "MentHlth": -0.003,
        "PhysHlth": -0.004,
        "DiffWalk": 0.20,
        "Sex": 0.25,
    }
    reference_ones = {
        "CholCheck", "PhysActivity", "Fruits", "Veggies", "AnyHealthcare"
    }
    for name, coefficient in coefficients.items():
        linear(name, coefficient, float(name in reference_ones))

    # BMI: no additional protection for extreme thinness; increasing risk
    # through overweight/obesity; taper at high BMI, cap the extreme tail.
    # The values below are slopes *after* each knot, not fitted weights.
    bmi_segments = (
        (20.0, 0.070),
        (25.0, 0.085),
        (32.0, 0.060),
        (40.0, 0.025),
        (50.0, 0.010),
        (60.0, 0.000),
    )
    previous_slope = 0.0
    for knot, slope in bmi_segments:
        change = slope - previous_slope
        hinge("BMI", knot, change)
        intercept -= change * max(27.0 - knot, 0.0)
        previous_slope = slope

    # Adjusted age effects rise most through middle age, then plateau.
    # The slight oldest-age decline reflects reported prevalence, including
    # survival/selection, rather than a claim about lifetime incidence.
    ordinal("Age", (
        -1.45, -1.40, -1.20, -1.00, -0.75, -0.50, -0.25,
        0.00, 0.18, 0.30, 0.34, 0.30, 0.16,
    ), reference=8)

    # General health also captures consequences of an existing diagnosis.
    # Poor versus fair health is less specific than good versus excellent.
    ordinal("GenHlth", (-1.18, -0.62, 0.00, 0.52, 0.74), reference=3)

    # Modest socioeconomic gradients after conditioning on health status.
    ordinal("Education", (0.16, 0.14, 0.10, 0.04, 0.00, -0.06), reference=5)
    ordinal("Income", (0.13, 0.11, 0.08, 0.04, 0.00, -0.045, -0.08, -0.12), reference=5)

    # Alcohol, cost barriers, and unhealthy-day coefficients describe this
    # cross-sectional *diagnosis* label. They are not causal health advice.
    # Small negative day effects allow for other causes of poor general
    # health once GenHlth, disability, and vascular conditions are included.
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W0[positive] = direct
    b[positive] = intercept
    W2[positive] = hidden_outputs
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
