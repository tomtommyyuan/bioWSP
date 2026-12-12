"""Hand-specified, bounded additive score for hourly ICU sepsis risk.

All cutoffs and contributions below are fixed clinical heuristics. There is no
training, calibration, data access, or randomness in this module.
"""

import numpy as np


def build(features, classes):
    """Construct the specified two-class model using feature and class names."""
    features = list(features)
    classes = list(classes)
    if len(features) != 80 or len(set(features)) != 80:
        raise ValueError("Expected 80 distinct feature names")
    if len(classes) != 2 or set(classes) != {"no_sepsis", "sepsis"}:
        raise ValueError("Expected the no_sepsis and sepsis classes")

    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("sepsis")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # This offset sets a heuristic decision threshold; it does not affect AUROC.
    b[positive] = -3.70
    hidden_rows, hidden_biases, output_weights = [], [], []

    def hinge(coefficients, bias, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[index[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(float(bias))
        output_weights.append(float(weight))

    def capped_affine(coefficients, bias, contribution):
        # contribution * clip(a @ x + bias, 0, 1), exactly, with two ReLUs.
        hinge(coefficients, bias, contribution)
        hinge(coefficients, bias - 1.0, -contribution)

    def ramp(name, start, end, contribution):
        # start -> zero risk; end -> maximum contribution. A descending interval
        # specifies a low-value abnormality, such as falling blood pressure.
        scale = 1.0 / (end - start)
        capped_affine({name: scale}, -start * scale, contribution)

    # (feature, beginning of abnormality, saturation point, maximum contribution)
    # Correlated blood-pressure, renal, oxygenation, and acid-base measurements
    # get smaller individual weights than the main inflammatory signs.
    clinical_terms = (
        ("HR",               80.0, 130.0, 1.00),
        ("Resp",             16.0,  30.0, 1.15),
        ("Temp",             37.2,  39.2, 1.50),
        ("Temp",             36.0,  34.0, 0.65),
        ("MAP",              75.0,  50.0, 0.50),
        ("SBP",             110.0,  75.0, 0.25),
        ("O2Sat",            96.0,  85.0, 0.40),
        ("FiO2",              0.3,   0.8, 0.45),
        ("WBC",              10.0,  25.0, 0.75),
        ("WBC",               4.0,   1.0, 0.60),
        ("Platelets",       180.0,  50.0, 0.65),
        ("Lactate",           1.5,   5.0, 0.90),
        ("BUN",              18.0,  70.0, 0.75),
        ("Creatinine",        1.2,   3.5, 0.35),
        ("Bilirubin_total",   1.2,   6.0, 0.45),
        ("BaseExcess",       -2.0, -12.0, 0.30),
        ("HCO3",             23.0,  14.0, 0.25),
        ("pH",                7.35,  7.15, 0.25),
        ("Glucose",         140.0, 280.0, 0.20),
        ("Glucose",          70.0,  40.0, 0.15),
        ("PTT",              35.0,  80.0, 0.20),
        ("Hgb",              11.0,   7.0, 0.20),
        ("Age",              40.0,  80.0, 0.30),
        ("AST",              60.0, 400.0, 0.15),
        ("Alkalinephos",    120.0, 300.0, 0.15),
    )
    for term in clinical_terms:
        ramp(*term)

    # Small extra contributions for combined physiological burdens. These are
    # clipped affine combinations, not strict AND gates or diagnosed syndromes.
    # Tachycardia, tachypnea, and fever together cross the first threshold sooner.
    capped_affine(
        {"HR": 1.0 / 50.0, "Resp": 1.0 / 16.0, "Temp": 1.0 / 2.0},
        -90.0 / 50.0 - 20.0 / 16.0 - 37.5 / 2.0 - 0.50,
        0.40,
    )
    # A linear surrogate for disproportionate tachycardia relative to SBP.
    capped_affine({"HR": 1.0 / 50.0, "SBP": -0.9 / 50.0}, 0.0, 0.25)
    # Lactate elevation together with low perfusion pressure.
    capped_affine(
        {"Lactate": 1.0 / 3.0, "MAP": -1.0 / 25.0},
        -2.0 / 3.0 + 65.0 / 25.0,
        0.30,
    )

    def saturating_curve(name, knots, levels, direction=1.0):
        # Continuous linear interpolation between knots, flat outside them.
        previous_slope = 0.0
        for i, knot in enumerate(knots):
            if i + 1 < len(knots):
                next_slope = (levels[i + 1] - levels[i]) / (knots[i + 1] - knot)
            else:
                next_slope = 0.0
            hinge({name: direction}, -knot, next_slope - previous_slope)
            previous_slope = next_slope

    # Longer stays provide a limited contextual prior. Slopes diminish and reach
    # zero; extremely long admissions cannot dominate the physiological score.
    saturating_curve(
        "ICULOS", (6.0, 24.0, 72.0, 168.0, 336.0),
        (0.0, 0.45, 1.05, 1.50, 1.65),
    )
    saturating_curve(
        "HospAdmTime", (0.0, 72.0, 336.0), (0.0, 0.30, 0.50), direction=-1.0,
    )

    # The indicator is 0 when a measurement is available in THIS hour. A recent
    # targeted test is weak evidence of clinical concern. Carried-forward values
    # still contribute normally: missingness does not mean a normal result.
    measurement_bonuses = {
        "Lactate": 0.22,
        "Temp": 0.10,
        "FiO2": 0.05,
        "pH": 0.04,
        "BaseExcess": 0.03,
        "PaCO2": 0.03,
        "WBC": 0.04,
        "Platelets": 0.03,
        "Creatinine": 0.03,
        "BUN": 0.03,
        "Bilirubin_total": 0.03,
        "PTT": 0.03,
    }
    for name, bonus in measurement_bonuses.items():
        W0[positive, index[name + "_missing"]] = -bonus
        b[positive] += bonus

    H = len(hidden_rows)
    if not 1 <= H <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    W2 = np.zeros((2, H), dtype=np.float64)
    W2[positive] = output_weights
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
