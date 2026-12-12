"""Manually specified clinical risk score; no fitted parameters.

The ReLU layer implements continuous, capped piecewise-linear effects.
Scores are intended for ranking, not as calibrated clinical probabilities.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    negative = classes.index("lsm_below_8")
    positive = classes.index("lsm_8_or_more")
    w0 = np.zeros((2, len(features)), dtype=float)
    bias = np.zeros(2, dtype=float)
    bias[positive] = -3.4
    hidden, offsets, outputs = [], [], []

    def linear(name, coefficient):
        w0[positive, idx[name]] += coefficient

    def curve(name, knots, values, reference, adjustment=None):
        """Flat tails, linear interpolation, zero at a healthy reference."""
        knots = np.asarray(knots, dtype=float)
        values = np.asarray(values, dtype=float)
        # Central adiposity may be more informative than total body mass.
        values *= {"AST": 0.85, "BMI": 0.75,
                   "waist_circumference": 1.5}.get(name, 1.0)
        slopes = np.diff(values) / np.diff(knots)
        jumps = np.diff(np.r_[0.0, slopes, 0.0])
        bias[positive] += values[0] - np.interp(reference, knots, values)
        for knot, jump in zip(knots, jumps):
            if abs(jump) < 1e-14:
                continue
            row = np.zeros(len(features), dtype=float)
            row[idx[name]] = 1.0
            if adjustment:
                for other, coefficient in adjustment.items():
                    row[idx[other]] += coefficient
            hidden.append(row)
            offsets.append(-knot)
            outputs.append(jump)

    # Adiposity and diabetes are major drivers of metabolic liver disease.
    curve("BMI", [20, 25, 30, 35, 40, 50],
          [-0.25, 0, 0.35, 0.8, 1.3, 2.0], 24)
    # Compare waist size after a modest allowance for male body size.
    # The missing-value adjustment makes imputed waist neutral in either sex.
    curve("waist_circumference", [75, 90, 105, 120, 140],
          [-0.3, 0, 0.35, 0.7, 1.05], 88,
          {"male": -8.0})
    # Male sex contributes modest risk beyond the waist-size allowance.
    linear("male", 0.45)
    linear("told_diabetes", 0.4)
    linear("told_borderline_diabetes", 0.2)
    curve("HbA1c", [5.4, 5.7, 6.5, 8, 11],
          [0, 0.1, 0.35, 0.6, 0.8], 5.4)
    # A weak age effect avoids letting age alone mimic advanced fibrosis.
    curve("age", [18, 35, 50, 65, 80],
          [-0.2, 0, 0.25, 0.4, 0.35], 35)

    # AST, ALT and GGT rise with hepatic injury; all have capped effects.
    curve("AST", [10, 20, 30, 50, 100, 250],
          [-0.2, 0, 0.5, 1.1, 1.8, 2.4], 25)
    curve("ALT", [10, 20, 40, 80, 200],
          [-0.1, 0, 0.25, 0.55, 0.9], 25)
    curve("GGT", [10, 20, 40, 80, 160, 400],
          [-0.15, 0, 0.4, 0.8, 1.2, 1.5], 25)

    # Thrombocytopenia and reduced albumin support more advanced disease.
    curve("platelets", [50, 100, 150, 200, 300, 450],
          [2.7, 1.8, 0.9, 0.3, -0.1, -0.15], 250)
    curve("albumin", [2.5, 3.5, 4, 4.5, 5],
          [1.8, 0.9, 0.35, 0, -0.1], 4.2)

    # Lower-weight corroborating signs of inflammation and cholestasis.
    curve("globulin", [2, 2.8, 3.5, 4.5],
          [-0.1, 0, 0.15, 0.4], 2.8)
    curve("ALP", [50, 80, 120, 250],
          [-0.1, 0, 0.15, 0.5], 70)
    curve("RDW", [12, 13, 15, 18],
          [0, 0, 0.2, 0.45], 13)

    # Waist is the only optional measurement with a sex-dependent reference.
    # Its imputed value lies on the same linear segment for both sexes;
    # this small sex/missing interaction is handled explicitly by one ReLU.
    row = np.zeros(len(features), dtype=float)
    row[idx["male"]] = 1.0
    row[idx["waist_circumference_missing"]] = 1.0
    hidden.append(row)
    offsets.append(-1.0)
    outputs.append(0.24)

    # APRI = (AST / 40) * 100 / platelets exceeds 0.5 exactly when
    # AST > 0.2 * platelets. Add a capped joint injury/platelet signal.
    for threshold, coefficient in ((0.0, 0.02), (50.0, -0.02)):
        row = np.zeros(len(features), dtype=float)
        row[idx["AST"]] = 1.0
        row[idx["platelets"]] = -0.2
        hidden.append(row)
        offsets.append(-threshold)
        outputs.append(coefficient)

    # Diabetes plus obesity may confer additional metabolic risk. The
    # large binary gate keeps this term off in nondiabetic clinical ranges.
    for threshold, coefficient in ((28.0, 0.05), (48.0, -0.05)):
        row = np.zeros(len(features), dtype=float)
        row[idx["BMI"]] = 1.0
        row[idx["told_diabetes"]] = 1000.0
        hidden.append(row)
        offsets.append(-1000.0 - threshold)
        outputs.append(coefficient)

    h = len(hidden)
    assert 1 <= h <= 64
    w2 = np.zeros((2, h), dtype=float)
    w2[positive] = outputs
    return {"W0": w0, "b": bias, "W1": np.asarray(hidden),
            "b1": np.asarray(offsets), "W2": w2}
