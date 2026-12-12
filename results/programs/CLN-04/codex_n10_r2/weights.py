import numpy as np


def build(features, classes):
    """Hand-specified clinical risk score, encoded as a single ReLU layer.

    No observations, fitted parameters, randomness, or external resources are
    used. Knot locations and effects reflect clinical ranges and deliberately
    saturate outside those ranges. The output is a ranking score, not a
    validated probability or diagnostic decision rule.
    """
    idx = {name: i for i, name in enumerate(features)}
    negative = classes.index("lsm_below_8")
    positive = classes.index("lsm_8_or_more")
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -3.0
    rows, biases, effects = [], [], []

    def hinge(terms, threshold, effect):
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        rows.append(row)
        biases.append(-float(threshold))
        effects.append(float(effect))

    def spline(name, knots, values, reference):
        """Encode a constant-tailed linear spline exactly using ReLU hinges."""
        nonlocal intercept
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.r_[0.0, slopes, 0.0])
        center = float(np.interp(reference, knots, values))
        intercept += float(values[0]) - center
        for knot, change in zip(knots, changes):
            if abs(change) < 1e-12:
                continue
            hinge({name: 1.0}, knot, change)

    def log_spline(name, knots, coefficient, reference):
        # These are values of a fixed analytic transformation, not a fit.
        spline(name, knots, coefficient * np.log(np.asarray(knots) / reference), reference)

    # Metabolic susceptibility: adiposity and diagnosed diabetes are central
    # drivers of metabolic liver disease. Waist captures central adiposity;
    # the smaller BMI effect also captures general obesity.
    linear[idx["male"]] = 0.20
    linear[idx["told_diabetes"]] = 0.65
    linear[idx["told_borderline_diabetes"]] = 0.22
    spline("age", [20, 65, 80], [-0.35, 0.28, 0.34], 45)
    spline("BMI", [18, 25, 35, 45, 55], [-0.49, 0, 0.77, 1.47, 1.75], 25)
    spline("waist_circumference", [75, 95, 140], [-0.36, 0, 1.08], 88)
    # Use the stronger of reported diabetes and glycemic evidence, capped at
    # one score unit, to avoid counting the same metabolic signal twice.
    hinge({"HbA1c": 1.0, "told_diabetes": -1.625,
           "told_borderline_diabetes": -0.55}, 5.4, 0.4)
    hinge({"HbA1c": 1.0}, 7.9, -0.4)

    # AST and GGT receive more weight than ALT: ALT is often normal in
    # established fibrosis, whereas hepatocyte injury can raise stiffness.
    log_spline("AST", [8, 15, 25, 40, 70, 120, 250, 500], 1.20, 25)
    log_spline("ALT", [8, 15, 25, 40, 70, 120, 250, 500], 0.15, 25)
    log_spline("GGT", [8, 20, 40, 80, 160, 320, 640], 0.50, 25)

    # Portal hypertension and reduced hepatic synthesis. High platelets are
    # not treated as indefinitely protective, and effects are bounded.
    spline("platelets", [50, 100, 150, 200, 300, 450], [2.4, 1.6, 0.70, 0.15, -0.05, -0.05], 250)
    spline("albumin", [2.8, 3.5, 4.2, 4.8], [1.8, 0.8, 0, -0.3], 4.2)

    # Unused measurements and all missingness indicators have zero weights.
    # Imputed GGT, HbA1c, and waist values are centered at their defaults.

    if not 1 <= len(rows) <= 64:
        raise ValueError("The manual model must contain at most 64 hidden units")
    W0 = np.zeros((2, n), dtype=np.float64)
    W0[positive] = linear
    b = np.zeros(2, dtype=np.float64)
    b[positive] = intercept
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = effects
    assert negative != positive
    return {"W0": W0, "b": b, "W1": np.asarray(rows),
            "b1": np.asarray(biases), "W2": W2}
