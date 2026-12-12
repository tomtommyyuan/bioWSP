"""Hand-specified antepartum NICU risk; no estimation or data access."""

import numpy as np


# Log-odds contributions chosen from general perinatal risk knowledge.
CONFIG = {
    "demographic_shape": "u_shaped",
    "age_scale": 1.0,
    "bmi_scale": 1.0,
    "nulliparity": 0.24,
    "multiparity": 0.055,
    "fetal_loss_scale": 1.0,
    "termination_scale": 1.0,
    "diabetes": 0.90,
    "hypertension": 1.20,
    "missing_bmi": 0.80,
    "missing_history": 0.20,
    "missing_condition": 0.20,
    "older_nulliparity": 0.05,
}


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("nicu")
    negative = classes.index("no_nicu")
    if len(features) != 13 or len(classes) != 2:
        raise ValueError("Expected the 13 antepartum inputs and two classes")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -2.65
    rows, biases, effects = [], [], []

    def hinge(name, slope, offset, effect, observed_only=True):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = slope
        missing = "missing__" + name
        if observed_only and missing in idx:
            # Imputed medians turn off every hinge for this feature.
            row[idx[missing]] = -100.0
        rows.append(row)
        biases.append(offset)
        effects.append(effect)

    def raw_hinge(name, location, scale, knot, effect, direction=1):
        hinge(name, direction * scale, direction * (location - knot), effect)

    # Approximate original units from the provided standardized summaries.
    # Smooth, asymmetric U-shaped age risk, weakest in the late twenties.
    age_knots = (
        (27.0, 0.022, -1),
        (20.0, 0.025, -1),
        (30.0, 0.018, 1),
        (35.0, 0.024, 1),
        (40.0, 0.016, 1),
    )
    if CONFIG["demographic_shape"] == "increasing":
        age_knots = ((15.0, 0.025, 1), (35.0, 0.020, 1), (40.0, 0.015, 1))
    for knot, effect, direction in age_knots:
        raw_hinge("MAGER", 29.5, 5.5, knot,
                  CONFIG["age_scale"] * effect, direction)

    # Low BMI and increasing obesity both carry modest excess risk.
    bmi_knots = (
        (22.0, 0.035, -1),
        (18.5, 0.015, -1),
        (25.0, 0.012, 1),
        (30.0, 0.008, 1),
        (40.0, -0.008, 1),
        (55.0, -0.012, 1),
    )
    if CONFIG["demographic_shape"] == "increasing":
        bmi_knots = ((18.5, 0.012, 1), (30.0, 0.008, 1),
                     (40.0, -0.008, 1), (55.0, -0.012, 1))
    for knot, effect, direction in bmi_knots:
        raw_hinge("BMI", 27.5, 6.75, knot,
                  CONFIG["bmi_scale"] * effect, direction)

    # Zero prior live births versus one; modest high-parity risk capped at 8.
    for knot, effect, direction in (
        (1.0, CONFIG["nulliparity"], -1),
        (0.0, -CONFIG["nulliparity"], -1),
        (3.0, CONFIG["multiparity"], 1),
        (8.0, -CONFIG["multiparity"], 1),
    ):
        raw_hinge("PRIORLIVE", 0.85 / 0.75, 1.0 / 0.75,
                  knot, effect, direction)

    # Prior fetal deaths have a larger contribution than other terminations.
    # Diminishing increments keep rare large counts from dominating.
    for knot, effect in ((0.0, 0.48), (1.0, -0.30),
                         (2.0, -0.08), (3.0, -0.10)):
        raw_hinge("PRIORDEAD", 0.08 / 5.90, 1.0 / 5.90,
                  knot, CONFIG["fetal_loss_scale"] * effect)
    for knot, effect in ((0.0, 0.14), (1.0, -0.05),
                         (3.0, -0.05), (5.0, -0.04)):
        raw_hinge("PRIORTERM", 0.48 / 1.45, 1.0 / 1.45,
                  knot, CONFIG["termination_scale"] * effect)

    # Binary conditions are standardized too: a whole condition must add
    # the chosen log-odds increment, rather than one increment per z-score.
    for name, zero, span, effect in (
        ("RF_PDIAB", -0.11, 9.48, CONFIG["diabetes"]),
        ("RF_PHYPE", -0.17, 5.97, CONFIG["hypertension"]),
    ):
        hinge(name, 1.0 / span, -zero / span, effect)
        hinge(name, 1.0 / span, -zero / span - 1.0, -effect)

    w0[positive, idx["missing__BMI"]] = CONFIG["missing_bmi"]
    for name in ("PRIORLIVE", "PRIORDEAD", "PRIORTERM"):
        w0[positive, idx["missing__" + name]] = CONFIG["missing_history"]
    for name in ("RF_PDIAB", "RF_PHYPE"):
        w0[positive, idx["missing__" + name]] = CONFIG["missing_condition"]

    if CONFIG["older_nulliparity"]:
        # Older first births can carry an additional age-associated risk.
        row = np.zeros(len(features), dtype=np.float64)
        row[idx["MAGER"]] = 5.5
        row[idx["PRIORLIVE"]] = -30.0 / 0.75
        row[idx["missing__PRIORLIVE"]] = -100.0
        rows.append(row)
        biases.append(29.5 - 35.0 - 30.0 * 0.85 / 0.75)
        effects.append(CONFIG["older_nulliparity"])

    w1 = np.asarray(rows, dtype=np.float64)
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[positive] = effects
    assert negative != positive and 1 <= len(rows) <= 64
    return {"W0": w0, "b": b, "W1": w1,
            "b1": np.asarray(biases, dtype=np.float64), "W2": w2}
