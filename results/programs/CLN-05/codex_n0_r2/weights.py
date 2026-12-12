"""Hand-specified score for self-reported coronary disease or heart attack.

All coefficients are fixed epidemiological judgments. There is no estimation,
data access, randomization, or calibration to observations in this module.
"""

import numpy as np


def build(features, classes):
    """Return a linear term and ReLU corrections in the supplied name order."""
    expected_features = {
        "Diabetes_binary", "HighBP", "HighChol", "CholCheck", "BMI",
        "Smoker", "Stroke", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
        "Income",
    }
    if len(features) != 21 or set(features) != expected_features:
        raise ValueError("Expected the 21 named survey features")
    if len(classes) != 2 or set(classes) != {"no_chd_or_mi", "chd_or_mi"}:
        raise ValueError("Expected the two named coronary-disease classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("chd_or_mi")
    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -3.65
    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []

    def add_linear(name, weight, reference=0.0):
        nonlocal intercept
        linear[idx[name]] += weight
        intercept -= weight * reference

    def add_hinge(terms, bias, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_outputs.append(weight)

    def add_table(name, values):
        """Interpolate fixed values at consecutive category codes 1, 2, ... ."""
        nonlocal intercept
        slopes = [right - left for left, right in zip(values, values[1:])]
        add_linear(name, slopes[0])
        intercept += values[0] - slopes[0]
        for knot in range(2, len(values)):
            add_hinge({name: 1.0}, -float(knot),
                      slopes[knot - 1] - slopes[knot - 2])

    # Conditional effects: overlapping diagnoses must not each receive the
    # much larger marginal association seen without the other covariates.
    for name, weight in (
        ("Diabetes_binary", 0.32),
        ("HighBP", 0.50),
        ("HighChol", 0.61),
        ("Smoker", 0.36),
        ("Stroke", 0.98),
        ("DiffWalk", 0.24),
        ("Sex", 0.74),
        ("NoDocbcCost", 0.14),
        ("Fruits", -0.015),
        ("Veggies", -0.015),
        # A small cross-sectional association, not a protective causal claim:
        # people may stop drinking after illness, and survival affects sampling.
        ("HvyAlcoholConsump", -0.22),
    ):
        add_linear(name, weight)

    add_linear("CholCheck", 0.12, reference=1.0)
    add_linear("AnyHealthcare", 0.07, reference=1.0)
    add_linear("PhysActivity", -0.07, reference=1.0)
    add_linear("Education", -0.035, reference=5.0)
    add_linear("Income", -0.035, reference=6.0)
    # Mental-health days have no additional assumed effect after general
    # health, physical health, disability, and socioeconomic circumstances.
    add_linear("MentHlth", 0.0)

    # Age effect relative to ages 65--69. The open-ended oldest group and
    # unequal youngest bin are treated as categories, not exact ages.
    add_table("Age", (
        -2.50, -2.34, -2.12, -1.86, -1.54, -1.21, -0.89,
        -0.58, -0.28, 0.00, 0.25, 0.47, 0.68,
    ))
    # General health includes consequences of existing disease. Its effect
    # is intentionally larger than those of physical-health days or walking.
    add_table("GenHlth", (-0.98, -0.58, 0.00, 0.56, 1.00))

    # Modest residual BMI effect after diabetes, BP, cholesterol, and health:
    # 0 at BMI 25; slight low-weight/frailty signal; flat above BMI 35.
    intercept += 0.018
    add_hinge({"BMI": -1.0}, 22.0, 0.018)
    add_hinge({"BMI": 1.0}, -22.0, -0.006)
    add_hinge({"BMI": 1.0}, -35.0, 0.006)

    # Diminishing incremental information from physical-health days.
    add_linear("PhysHlth", 0.006)
    add_hinge({"PhysHlth": 1.0}, -10.0, -0.004)

    # On the specified domains these hinges are exactly binary-gated effects:
    # HighBP * max(10 - Age, 0) and Diabetes * max(10 - Age, 0).
    # The same diagnoses distinguish younger adults somewhat more strongly.
    add_hinge({"Age": -1.0, "HighBP": 9.0}, 1.0, 0.025)
    add_hinge({"Age": -1.0, "Diabetes_binary": 9.0}, 1.0, 0.035)
    # Slight narrowing of the male/female difference in the oldest groups.
    add_hinge({"Age": 1.0, "Sex": 3.0}, -13.0, -0.025)

    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    w0[positive] = linear
    b[positive] = intercept
    w2[positive] = np.asarray(hidden_outputs, dtype=np.float64)
    return {
        "W0": w0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
