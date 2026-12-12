import numpy as np


def build(features, classes):
    """Compile a fixed clinical ranking rule into one bounded ReLU layer.

    All knots and effects below are hand specified. No data are loaded, and
    neither parameters nor the intercept are estimated. The output is a risk
    ranking for liver stiffness >= 8 kPa, not a calibrated probability.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"lsm_below_8", "lsm_8_or_more"}:
        raise ValueError("Unexpected classes")
    positive = classes.index("lsm_8_or_more")
    n = len(features)
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -3.5
    rows, offsets, effects = [], [], []

    def hinge(terms, offset, effect):
        if effect == 0.0:
            return
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        rows.append(row)
        offsets.append(float(offset))
        effects.append(float(effect))

    def spline(name, knots, values):
        """Continuous linear interpolation, constant outside the end knots."""
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.concatenate(([0.0], slopes, [0.0])))
        b[positive] += values[0]
        for knot, change in zip(knots, changes):
            hinge({name: 1.0}, -knot, change)

    def capped_ramp(terms, offset, width, slope):
        """slope * clip(sum(terms * x) + offset, 0, width)."""
        hinge(terms, offset, slope)
        hinge(terms, offset - width, -slope)

    # Baseline: a 45-year-old woman, BMI 25, AST/ALT/GGT 25, platelets
    # 250, albumin 4.2, without diabetes or additional abnormalities.
    W0[positive, idx["male"]] = 0.25
    W0[positive, idx["told_diabetes"]] = 0.70
    W0[positive, idx["told_borderline_diabetes"]] = 0.22

    # Duration of exposure matters, but age alone is a weak stiffness marker.
    spline("age", [20, 45, 65], [-0.60, 0.0, 0.30])

    # Adiposity is a major driver of metabolic liver disease. The incremental
    # effect tapers in severe obesity rather than extrapolating indefinitely.
    spline("BMI", [18, 25, 30, 35, 45, 55],
           [-0.45, 0.0, 0.60, 1.15, 1.95, 2.35])

    # A modest central-adiposity contribution beyond BMI. The affine index
    # approximates excess waist relative to stature, with a sex adjustment.
    # Missing waist or height disables it over plausible human measurements.
    capped_ramp({"waist_circumference": 1.0, "height": -0.5, "male": -5.0,
                 "waist_circumference_missing": -300.0,
                 "height_missing": -300.0},
                -5.0, 40.0, 0.020)

    # Rough logarithmic dose responses: AST carries the main hepatocellular
    # signal; ALT contributes less; GGT adds metabolic/alcohol/cholestatic
    # information. Typical imputed values have exactly zero contribution.
    spline("AST", [12, 25, 40, 80, 160, 320],
           [-0.55, 0.0, 0.62, 1.40, 2.10, 2.65])
    spline("ALT", [10, 25, 50, 100, 250],
           [-0.15, 0.0, 0.22, 0.40, 0.55])
    spline("GGT", [10, 25, 50, 100, 200, 400],
           [-0.22, 0.0, 0.35, 0.70, 1.02, 1.25])

    # Bounded AST predominance. The absolute offset avoids interpreting a
    # large AST/ALT ratio caused solely by very low ALT as strong evidence.
    capped_ramp({"AST": 1.0, "ALT": -0.8}, -15.0, 35.0, 0.012)

    # Portal-hypertension and synthetic-function signals. Platelet effects
    # are deliberately small in the normal/high range and steeper below 200.
    spline("platelets", [40, 100, 150, 200, 250, 350],
           [1.90, 1.35, 0.72, 0.25, 0.0, -0.15])
    spline("albumin", [2.5, 3.3, 3.8, 4.2, 4.8],
           [1.65, 0.95, 0.35, 0.0, -0.12])

    # Glycemic severity augments the reported diagnosis. Raising the ramp's
    # starting point in known diabetes limits counting the same signal twice.
    capped_ramp({"HbA1c": 1.0, "told_diabetes": -1.0,
                 "told_borderline_diabetes": -0.4},
                -5.7, 3.0, 0.30)
    # Standard-profile glucose is not necessarily fasting: use a small effect
    # and a high threshold. Fasting-subsample availability is not a predictor.
    capped_ramp({"serum_glucose": 1.0, "told_diabetes": -70.0,
                 "told_borderline_diabetes": -30.0},
                -140.0, 110.0, 0.0018)

    # Supporting abnormalities receive small, capped contributions because
    # each has common causes unrelated to liver fibrosis. Their imputations
    # are below the activation thresholds, so missing means no added evidence.
    capped_ramp({"globulin": 1.0}, -3.0, 1.5, 0.22)
    capped_ramp({"ALP": 1.0}, -110.0, 150.0, 0.002)
    capped_ramp({"total_bilirubin": 1.0}, -1.3, 2.2, 0.12)
    capped_ramp({"RDW": 1.0}, -13.5, 4.0, 0.07)
    capped_ramp({"MCV": 1.0}, -96.0, 14.0, 0.015)

    H = len(rows)
    if not 1 <= H <= 64:
        raise ValueError("Hidden-layer budget exceeded")
    W2 = np.zeros((2, H), dtype=np.float64)
    W2[positive] = np.asarray(effects, dtype=np.float64)
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
