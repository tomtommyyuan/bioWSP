"""Hand-specified antepartum risk ranking; no data access or fitted constants."""

import numpy as np


def build(features, classes):
    expected_features = (
        "MAGER", "BMI", "PRIORLIVE", "PRIORDEAD", "PRIORTERM",
        "RF_PDIAB", "RF_PHYPE", "missing__BMI", "missing__PRIORLIVE",
        "missing__PRIORDEAD", "missing__PRIORTERM", "missing__RF_PDIAB",
        "missing__RF_PHYPE",
    )
    expected_classes = ("not_ventilated_over_6h", "ventilated_over_6h")
    if len(features) != 13 or set(features) != set(expected_features):
        raise ValueError("Expected the 13 antepartum features in TASK.md")
    if len(classes) != 2 or set(classes) != set(expected_classes):
        raise ValueError("Expected the two ventilation outcome classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ventilated_over_6h")
    W0 = np.zeros((2, 13), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # Only the score ordering matters. This offset is not a calibration claim.
    b[positive] = -4.40
    W0[positive, idx["missing__BMI"]] = 0.10

    rows, biases, gains = [], [], []

    def capped_ramp(coefficients, offset, gain):
        """Add gain * clip(sum(coefficients * x) + offset, 0, 1)."""
        row = np.zeros(13, dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        rows.extend((row, row.copy()))
        biases.extend((offset, offset - 1.0))
        gains.extend((gain, -gain))

    def feature_ramp(name, start, width, gain, direction=1.0):
        coefficients = {name: direction / width}
        missing = "missing__" + name
        if missing in idx:
            # Missing inputs contain the stated training median. A shift of
            # four ramp widths puts that imputed value below both hinges.
            coefficients[missing] = -4.0
        capped_ramp(coefficients, -direction * start / width, gain)

    # Age: modest teenage risk and an increasingly steep advanced-age effect.
    # The standardized thresholds roughly mark the early 20s, early 30s,
    # and mid-to-late 30s; they are clinical choices, not fitted cut points.
    feature_ramp("MAGER", -0.85, 1.50, 0.375, direction=-1.0)
    feature_ramp("MAGER", 0.45, 2.60, 0.416)
    feature_ramp("MAGER", 1.15, 1.90, 0.418)

    # BMI: a shallow low-risk region, underweight risk, and increasing obesity
    # risk. Broad thresholds avoid pretending that the raw BMI scale is known.
    feature_ramp("BMI", -0.90, 1.20, 0.396, direction=-1.0)
    feature_ramp("BMI", 0.10, 3.60, 0.648)
    feature_ramp("BMI", 1.80, 1.90, 0.152)

    # The supplied PRIORLIVE scale places zero births near -0.85 and one
    # near -0.10. Risk falls after the first birth and rises at high parity.
    feature_ramp("PRIORLIVE", -0.10, 0.75, 0.24, direction=-1.0)
    feature_ramp("PRIORLIVE", 1.40, 3.75, 0.4125)

    # Previous deaths receive a larger increment than other terminations.
    # Both effects saturate, so unusual counts cannot dominate the score.
    feature_ramp("PRIORDEAD", -0.08, 5.90, 0.65)
    feature_ramp("PRIORDEAD", 5.82, 11.80, 0.40)
    feature_ramp("PRIORTERM", -0.48, 2.20, 0.22)
    feature_ramp("PRIORTERM", 1.72, 4.40, 0.264)

    # The binary risk factors were standardized, too. Undo their reported
    # absent-to-present spans instead of weighting a one-SD increase as a
    # disease diagnosis. Hypertension and diabetes are the strongest common
    # single-factor increments; their joint contribution remains additive.
    feature_ramp("RF_PDIAB", -0.11, 9.48, 0.95)
    feature_ramp("RF_PHYPE", -0.17, 5.97, 1.25)

    # A small reporting-uncertainty increment shared by all missing flags.
    # Capping the sum avoids counting a common reporting gap six times.
    capped_ramp({name: 1.0 for name in features if name.startswith("missing__")},
                0.0, 0.12)

    W1 = np.asarray(rows, dtype=np.float64)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = np.asarray(gains, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
