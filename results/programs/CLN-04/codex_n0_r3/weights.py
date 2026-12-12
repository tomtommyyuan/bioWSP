"""Hand-specified clinical risk score; no data access, fitting, or randomness.

All coefficients are clinical heuristics. The output ranks the likelihood of
LSM >= 8 kPa; it is not a validated fibrosis diagnosis or calibrated probability.
"""

import numpy as np


def build(features, classes):
    """Compile fixed, bounded piecewise-linear effects into one ReLU layer."""
    if len(features) != 114 or len(set(features)) != 114:
        raise ValueError("Expected 114 distinct feature names")
    if len(classes) != 2 or set(classes) != {"lsm_below_8", "lsm_8_or_more"}:
        raise ValueError("Unexpected class names")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("lsm_8_or_more")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # A heuristic operating point only: this constant cannot change AUROC.
    b[positive] = -3.5
    rows, offsets, output_weights = [], [], []

    def hinge(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(float(offset))
        output_weights.append(float(coefficient))

    def curve(name, knots, slopes, reference):
        """Continuous curve, flat outside knots, centered at reference.

        slopes[j] is the derivative between knots[j] and knots[j + 1].
        For optional measurements, reference equals the supplied imputation,
        so an absent measurement contributes exactly zero.
        """
        if len(slopes) != len(knots) - 1:
            raise ValueError("Each interval needs one slope")
        previous_slope = 0.0
        for j, knot in enumerate(knots):
            next_slope = slopes[j] if j < len(slopes) else 0.0
            change = next_slope - previous_slope
            if change != 0.0:
                hinge({name: 1.0}, -knot, change)
                b[positive] -= change * max(reference - knot, 0.0)
            previous_slope = next_slope

    def capped_effect(terms, lower, upper, coefficient, missing=None):
        """coefficient * clip(terms @ x - lower, 0, upper - lower).

        For a missing input, moving the second hinge to the first makes
        their outputs cancel identically, even if other inputs vary.
        """
        hinge(terms, -lower, coefficient)
        upper_terms = dict(terms)
        if missing is not None:
            upper_terms[missing] = upper_terms.get(missing, 0.0) + upper - lower
        hinge(upper_terms, -upper, -coefficient)

    # Metabolic substrate. Obesity remains informative when enzymes are normal.
    # Diminishing slopes limit extrapolation at very high BMI.
    curve("BMI", (18.0, 25.0, 35.0, 45.0, 55.0),
          (0.05, 0.12, 0.09, 0.04), 24.0)
    W0[positive, idx["male"]] = 0.20
    W0[positive, idx["told_diabetes"]] = 0.65
    W0[positive, idx["told_borderline_diabetes"]] = 0.25
    curve("HbA1c", (5.7, 9.7), (0.20,), 5.4)
    # Random serum glucose is a weaker supporting signal than HbA1c/history.
    curve("serum_glucose", (110.0, 210.0), (0.002,), 95.0)

    # Mild age effect: avoid the large age penalty of an unmodified FIB-4.
    curve("age", (30.0, 65.0), (0.012,), 45.0)

    # Waist adds a small signal for central adiposity at a given BMI and sex.
    # r = waist(cm) - 2*BMI - 34 - 6*male; effect = .018*clip(r, -20, 20).
    # The residual definition and all its coefficients are hand chosen.
    capped_effect({"waist_circumference": 1.0, "BMI": -2.0, "male": -6.0},
                  34.0, 54.0, 0.018, "waist_circumference_missing")
    capped_effect({"waist_circumference": -1.0, "BMI": 2.0, "male": 6.0},
                  -34.0, -14.0, -0.018, "waist_circumference_missing")

    # Injury markers: substantial AST, smaller ALT, and a saturating GGT effect.
    # These curves resemble diminishing log effects without logs or division.
    curve("AST", (15.0, 25.0, 40.0, 80.0, 160.0),
          (0.025, 0.035, 0.018, 0.006), 25.0)
    curve("ALT", (15.0, 60.0), (0.008,), 25.0)
    curve("GGT", (15.0, 30.0, 60.0, 120.0, 240.0, 480.0),
          (0.015, 0.010, 0.005, 0.0025, 0.00125), 25.0)
    # Small, bounded AST predominance term; no unstable ratio at low ALT.
    capped_effect({"AST": 1.0, "ALT": -0.8}, 10.0, 60.0, 0.012)

    # Portal hypertension / synthetic function. Low platelets matter much more
    # than differences between normal and mildly elevated platelet counts.
    curve("platelets", (50.0, 150.0, 220.0, 350.0),
          (-0.016, -0.008, -0.001), 250.0)
    curve("albumin", (2.8, 4.0, 4.6), (-1.10, -0.35), 4.2)

    # Small supporting effects; none can outweigh the main signals by itself.
    curve("ALP", (80.0, 200.0), (0.003,), 70.0)
    curve("globulin", (3.0, 4.5), (0.25,), 2.8)
    curve("total_bilirubin", (1.2, 3.0), (0.20,), 0.6)
    curve("RDW", (13.0, 17.0), (0.10,), 13.0)
    curve("MCV", (92.0, 106.0), (0.018,), 90.0)

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = output_weights
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
