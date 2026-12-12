"""Hand-specified liver-stiffness ranking model; no learned parameters.

All tables below express clinical judgments in additive score units.  The
ReLU layer represents continuous piecewise-linear functions with constant
tails.  Its weights are obtained algebraically from the declared slopes.
"""

import numpy as np


def build(features, classes):
    """Return numpy parameters for the prescribed two-logit architecture."""
    idx = {name: i for i, name in enumerate(features)}
    if len(classes) != 2 or set(classes) != {"lsm_below_8", "lsm_8_or_more"}:
        raise ValueError("Expected the two liver-stiffness classes")
    positive = classes.index("lsm_8_or_more")
    n = len(features)
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    rows, biases, outputs = [], [], []

    # This offset is a convention, not an estimated probability calibration.
    b[positive] = -3.1
    W0[positive, idx["male"]] = 0.18
    W0[positive, idx["told_diabetes"]] = 0.60
    W0[positive, idx["told_borderline_diabetes"]] = 0.20

    def spline(coefficients, knots, values, anchor):
        """Encode a declared table, centered at anchor, with flat tails.

        For successive segment slopes s, the output weight at each knot is
        the change in s there.  Interpolation only evaluates the hand-written
        table at its reference value; it does not estimate any parameters.
        """
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.concatenate(([0.0], slopes, [0.0])))
        b[positive] += values[0] - np.interp(anchor, knots, values)
        for knot, change in zip(knots, changes):
            if change == 0.0:
                continue
            row = np.zeros(n, dtype=np.float64)
            for name, coefficient in coefficients.items():
                row[idx[name]] = coefficient
            rows.append(row)
            biases.append(-knot)
            outputs.append(change)

    def effect(name, knots, values, anchor):
        spline({name: 1.0}, knots, values, anchor)

    # Age is a modest prior: avoid giving old age the dominant influence it
    # has in some serum indices developed for advanced rather than early disease.
    effect("age", [25, 60, 80], [0.0, 0.525, 0.605], 45)

    # Obesity is central to metabolic liver disease.  The slope tapers at very
    # high BMI.  Waist supplies a smaller, height- and sex-adjusted contribution.
    effect("BMI", [18, 25, 35, 45, 60], [-0.35, 0.0, 1.05, 1.90, 2.45], 24)
    spline(
        {
            "waist_circumference": 1.0,
            "height": -0.55,
            "male": -5.0,
            "waist_circumference_missing": -1000.0,
            "height_missing": -1000.0,
        },
        [0, 40], [0.0, 0.70], 0,
    )

    # Modest additional glycemia information, given the separate diagnosis
    # term.  Do not use fasting-subsample participation as a risk signal.
    effect("HbA1c", [5.4, 6.5, 8.5, 11], [0.0, 0.25, 0.45, 0.55], 5.4)

    # AST supplies the principal hepatocellular signal; ALT adds less, since
    # isolated ALT elevation is common in steatosis without substantial fibrosis.
    effect("AST", [10, 20, 35, 60, 120, 250],
           [-0.40, -0.20, 0.40, 1.00, 1.65, 2.10], 25)
    effect("ALT", [10, 25, 50, 100], [-0.08, 0.0, 0.15, 0.20], 25)
    effect("GGT", [10, 25, 50, 100, 200, 500],
           [-0.10, 0.0, 0.30, 0.60, 0.90, 1.10], 25)

    # A bounded AST-dominance contribution adds information about advanced or
    # alcohol-associated disease without division by a potentially tiny ALT.
    spline({"AST": 1.0, "ALT": -1.0}, [5, 65], [0.0, 0.30], 0)

    # Portal-hypertension and synthetic-function clues.  High normal platelets
    # and albumin have only modest protective effects; low values matter more.
    effect("platelets", [50, 100, 150, 200, 250, 350],
           [1.55, 1.15, 0.65, 0.20, 0.0, -0.15], 250)
    effect("albumin", [2.5, 3.2, 3.8, 4.2, 4.8],
           [1.20, 0.90, 0.35, 0.0, -0.15], 4.2)

    # Secondary, nonspecific clues are deliberately weaker and bounded.
    effect("ALP", [70, 110, 200, 400], [0.0, 0.08, 0.26, 0.40], 70)
    effect("globulin", [2.8, 3.2, 4.0, 5.0], [0.0, 0.12, 0.30, 0.40], 2.8)
    effect("RDW", [13, 15, 19], [0.0, 0.16, 0.30], 13)
    effect("total_bilirubin", [1.0, 2.5, 5.0], [0.0, 0.15, 0.35], 0.6)

    # The other class's logit stays zero; the positive-class logit is the score
    # for the supplied class order.  Unused measurements have exactly zero weight.
    H = len(rows)
    if not 1 <= H <= 64:
        raise ValueError("Hidden-layer budget exceeded")
    W2 = np.zeros((2, H), dtype=np.float64)
    W2[positive] = outputs
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": W2,
    }
