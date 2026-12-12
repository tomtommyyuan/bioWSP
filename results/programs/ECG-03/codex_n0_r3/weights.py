import numpy as np


def build(features, classes):
    """Hand-set, bounded ECG morphology rules; no fitting or external inputs.

    ECGdeli's R is the dominant signed deflection, not necessarily an
    anatomical R wave. For positive R, -Q - a*R measures an excessive Q;
    for negative R, it measures a small initial r relative to the main S/QS.
    All thresholds below are fixed physiological heuristics in mV or ms.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 93 or len(idx) != 93:
        raise ValueError("Expected 93 distinct feature names")
    if len(classes) != 2 or set(classes) != {"no_mi_statement", "mi_statement"}:
        raise ValueError("Unexpected classes")

    mi = classes.index("mi_statement")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[mi] = -2.0  # Fixed decision offset, not a fitted probability intercept.
    rows, offsets, outputs = [], [], []

    def hinge(coefficients, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] += value
        rows.append(row)
        offsets.append(float(offset))
        outputs.append(float(weight))

    def ramp(coefficients, threshold, width, weight):
        # weight * clip((dot(coefficients, x) - threshold) / width, 0, 1)
        scaled = {name: value / width for name, value in coefficients.items()}
        hinge(scaled, -threshold / width, weight)
        hinge(scaled, -(threshold + width) / width, -weight)

    # a, minimum excess (mV), saturation width (mV), score contribution.
    # V1 and III can have normal negative complexes: require more regional
    # support by giving them less weight. Small septal q waves in lateral
    # leads are allowed. Threshold ratios increase toward the left chest.
    q_rules = {
        "I":   (0.22, 0.035, 0.15, 0.65),
        "II":  (0.22, 0.030, 0.14, 0.95),
        "III": (0.18, 0.045, 0.16, 0.30),
        "aVL": (0.22, 0.035, 0.14, 0.55),
        "aVF": (0.22, 0.030, 0.14, 0.85),
        "V1":  (0.06, 0.015, 0.07, 0.40),
        "V2":  (0.10, 0.015, 0.10, 0.90),
        "V3":  (0.15, 0.020, 0.12, 1.00),
        "V4":  (0.20, 0.025, 0.15, 0.80),
        "V5":  (0.24, 0.035, 0.16, 0.55),
        "V6":  (0.24, 0.035, 0.14, 0.55),
    }

    def q_contrast(lead_weights, duration_discount):
        coefficients = {"QRS_Dur_Global": -duration_discount}
        for lead, weight in lead_weights.items():
            coefficients["Q_Amp_" + lead] = -weight
            coefficients["R_Amp_" + lead] = -weight * q_rules[lead][0]
        return coefficients

    # At the supplied QRS median of 160 ms, there is no duration adjustment.
    # Longer QRS makes a given amplitude contrast less convincing.
    local_discount = 0.0004  # mV per ms
    for lead, (_, threshold, width, weight) in q_rules.items():
        ramp(q_contrast({lead: 1.0}, local_discount),
             threshold - 160.0 * local_discount, width, weight)

    # Additional bounded support from neighboring leads. These are averages,
    # not claims that strict logical two-lead criteria can be recovered.
    regional_q_rules = (
        ({"II": 0.5, "aVF": 0.5}, 0.035, 0.11, 0.95),
        ({"II": 0.4, "III": 0.2, "aVF": 0.4}, 0.045, 0.13, 0.60),
        ({"V1": 0.5, "V2": 0.5}, 0.035, 0.08, 0.55),
        ({"V2": 0.5, "V3": 0.5}, 0.040, 0.09, 0.75),
        ({"V3": 0.5, "V4": 0.5}, 0.050, 0.11, 0.70),
        ({"I": 0.5, "aVL": 0.5}, 0.045, 0.12, 0.55),
        ({"V5": 0.5, "V6": 0.5}, 0.050, 0.14, 0.60),
    )
    regional_discount = 0.0008
    for lead_weights, threshold, width, weight in regional_q_rules:
        ramp(q_contrast(lead_weights, regional_discount),
             threshold - 160.0 * regional_discount, width, weight)

    # Loss of anterior positive activation. In an rS complex the initial
    # positive r is usually Q_Amp; after transition it is usually R_Amp.
    # Either can supply the expected positive amplitude. Capping each term
    # prevents a large normal R from overwhelming an infarct in another area.
    # If both are positive, their contributions add (an approximation).
    for lead, amplitude, weight in (
        ("V2", 0.22, 0.65),
        ("V3", 0.35, 0.85),
        ("V4", 0.50, 0.65),
    ):
        bias[mi] += weight
        ramp({"Q_Amp_" + lead: 1.0}, 0.0, amplitude, -weight)
        ramp({"R_Amp_" + lead: 1.0}, 0.0, amplitude, -weight)

    # Regional T inversion is supporting evidence, not a dominant rule.
    # Avoid isolated T inversion in III, aVR or V1, where it can be normal.
    for lead_weights, threshold, width, weight in (
        ({"II": 0.5, "aVF": 0.5}, 0.025, 0.18, 0.40),
        ({"V2": 1 / 3, "V3": 1 / 3, "V4": 1 / 3}, 0.020, 0.22, 0.55),
        ({"I": 0.25, "aVL": 0.25, "V5": 0.25, "V6": 0.25},
         0.025, 0.18, 0.45),
    ):
        ramp({"T_Amp_" + lead: -value for lead, value in lead_weights.items()},
             threshold, width, weight)

    # ST Gaussian-fit offsets are not conventional J-point measurements.
    # Center only on the medians explicitly supplied in TASK.md, then use
    # small, capped regional contrasts rather than textbook STEMI cutoffs.
    st_medians = {
        "I": 0.0, "II": -0.030, "III": -0.050, "aVL": 0.025,
        "aVF": -0.040, "V2": 0.230, "V3": 0.165,
        "V4": 0.070, "V5": 0.0, "V6": -0.030,
    }
    inferior = {"II": 1 / 3, "III": 1 / 3, "aVF": 1 / 3}
    high_lateral = {"I": 0.5, "aVL": 0.5}
    anterior = {"V2": 1 / 3, "V3": 1 / 3, "V4": 1 / 3}
    lateral = {"I": 0.25, "aVL": 0.25, "V5": 0.25, "V6": 0.25}
    for elevated, reciprocal, weight in (
        (inferior, high_lateral, 0.40),
        (anterior, inferior, 0.40),
        (lateral, inferior, 0.30),
    ):
        coefficients = {}
        center = 0.0
        for group, sign in ((elevated, 1.0), (reciprocal, -1.0)):
            for lead, value in group.items():
                name = "ST_Elev_" + lead
                coefficients[name] = coefficients.get(name, 0.0) + sign * value
                center += sign * value * st_medians[lead]
        ramp(coefficients, center + 0.15, 0.30, weight)

    # Competing explanations: marked conduction delay and high chest voltage.
    # The duration threshold respects ECGdeli's elevated measurement scale.
    # R_V5 - R_V2 approximates lateral R plus anterior S only in the usual
    # polarity pattern, so its penalty is deliberately limited.
    ramp({"QRS_Dur_Global": 1.0}, 185.0, 50.0, -1.20)
    ramp({"R_Amp_V5": 1.0, "R_Amp_V2": -1.0}, 3.8, 2.2, -0.80)

    w1 = np.asarray(rows, dtype=np.float64)
    b1 = np.asarray(offsets, dtype=np.float64)
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[mi] = np.asarray(outputs, dtype=np.float64)
    assert w1.shape == (64, 93)
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
