"""Hand-specified, bounded metabolic-risk score; no training or data access.

The score uses the structure of fatty-liver indices, with additional ALT/AST,
glycemia, and age terms. All knots and effects below are clinical heuristics.
Piecewise-linear functions are represented exactly by one ReLU hidden layer.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {
        "cap_below_274", "cap_274_or_more"
    }:
        raise ValueError("Unexpected classes")

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -0.45
    hidden_rows, hidden_biases, hidden_effects = [], [], []

    def hinge(coefficients, bias, effect):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(float(bias))
        hidden_effects.append(float(effect))

    def curve(name, knots, values, reference, missing_fill=None):
        """Constant outside knots; subtract the value at a reference input.

        A missing observation contributes zero, assuming the documented fixed
        imputation. Missingness itself is not treated as evidence of disease.
        """
        nonlocal intercept
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        reference_effect = float(np.interp(reference, knots, values))
        intercept += float(values[0]) - reference_effect
        previous_slope = 0.0
        slopes = np.diff(values) / np.diff(knots)
        for knot, slope in zip(knots, np.r_[slopes, 0.0]):
            slope = float(slope)
            if abs(slope - previous_slope) > 1e-14:
                hinge({name: 1.0}, -float(knot), slope - previous_slope)
            previous_slope = slope
        if missing_fill is not None:
            imputed_effect = float(np.interp(missing_fill, knots, values))
            linear[idx[name + "_missing"]] -= imputed_effect - reference_effect

    def log_curve(name, knots, effect, reference):
        """A capped log effect, approximated by fixed linear segments."""
        curve(name, knots, effect * np.log(np.asarray(knots)), reference)

    # Adiposity carries the largest share of the score. Effects flatten at
    # severe obesity, so an extreme body measure cannot overwhelm all labs.
    # Reference participant: BMI 28, waist 98 cm, height 165 cm.
    curve("BMI", [16, 25, 35, 45, 60],
          [-1.56, -0.39, 0.91, 1.71, 2.31], 28)
    curve("waist_circumference", [55, 80, 110, 130, 160],
          [-2.15, -0.90, 0.60, 1.40, 2.00], 98)
    # A small frame-size adjustment to an absolute waist measurement.
    curve("height", [140, 190], [0.30, -0.30], 165,
          missing_fill=170)

    # Core fatty-liver-index features. Nonfasting triglycerides and nonspecific
    # GGT get restrained effects. ALT contributes both an absolute liver-enzyme
    # signal and, together with the negative AST term, an ALT/AST signal:
    # 0.85 log(ALT) - 0.35 log(AST) = 0.50 log(ALT) + 0.35 log(ALT/AST).
    log_curve("triglycerides", [35, 60, 100, 160, 250, 400, 650],
              0.65, 120)
    log_curve("GGT", [7, 12, 20, 35, 60, 100, 180], 0.35, 22)
    log_curve("ALT", [7, 12, 20, 32, 50, 80, 140], 0.85, 22)
    log_curve("AST", [10, 16, 24, 40, 70, 120], -0.35, 22)

    # Age has diminishing positive effects through middle age. A small decline
    # in older adults avoids treating age as an unlimited source of liver fat.
    # The explicit adolescent segment is useful because this cohort starts at 12.
    curve("age", [12, 20, 35, 55, 70, 80],
          [-0.80, -0.40, -0.15, 0.15, 0.15, 0.00], 45)
    linear[idx["male"]] += 0.15

    # HbA1c reflects longer-term dysglycemia; serum glucose is more meal-sensitive.
    # Saturation and modest history effects limit double counting diabetes.
    curve("HbA1c", [4.8, 5.4, 5.7, 6.5, 8.0, 11.0],
          [-0.12, 0.00, 0.12, 0.44, 0.74, 0.89], 5.4,
          missing_fill=5.4)
    curve("serum_glucose", [80, 100, 140, 220, 350],
          [-0.06, 0.00, 0.12, 0.24, 0.24], 95,
          missing_fill=95)
    linear[idx["told_diabetes"]] += 0.35
    linear[idx["told_borderline_diabetes"]] += 0.15

    # Uric acid is a weak additional metabolic signal. Its small bounded effect
    # is deliberately secondary to adiposity, liver enzymes, and glycemia.
    curve("uric_acid", [3, 5, 7, 9], [-0.16, 0.00, 0.16, 0.24], 5,
          missing_fill=5)

    # Features without a clear independent steatosis signal have zero weights.
    # In particular fasting-subsample membership is not a risk factor, and the
    # intermittently measured fasting glucose is redundant with the above.
    hidden_count = len(hidden_rows)
    if not 1 <= hidden_count <= 64:
        raise ValueError("Hidden-layer budget exceeded")
    positive = classes.index("cap_274_or_more")
    negative = classes.index("cap_below_274")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, hidden_count), dtype=np.float64)
    # Symmetric logits preserve the intended logit difference exactly.
    for row, scale in ((positive, 0.5), (negative, -0.5)):
        W0[row] = scale * linear
        b[row] = scale * intercept
        W2[row] = scale * np.asarray(hidden_effects)
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
