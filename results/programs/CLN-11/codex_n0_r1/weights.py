import numpy as np


def build(features, classes):
    """Construct a deterministic, entirely hand-specified antepartum risk score.

    All effects below are clinical priors, not fitted estimates. Thresholds are
    in the standardized units documented in TASK.md. A pair of ReLU units
    implements each bounded ramp: relu(t) - relu(t - width).
    """
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("nicu")
    negative = classes.index("no_nicu")
    if len(features) != 13 or len(idx) != 13 or len(classes) != 2:
        raise ValueError("Expected the 13 antepartum features and two classes")
    if positive == negative:
        raise ValueError("Class labels must be distinct")

    # (feature, direction, threshold, ramp width, log-score slope).
    # In particular, count-feature increments are inferred approximately from
    # the documented standardized zero, median, and upper percentile values.
    live_step = 0.75
    death_step = 5.90
    term_step = (3.87 - (-0.48)) / 4.0
    diabetes_step = 9.37 - (-0.11)
    hypertension_step = 5.80 - (-0.17)

    ramps = [
        # Lowest age contribution through the middle reproductive ages;
        # gradual increases at young ages and beyond roughly the early 30s.
        ("MAGER", -1.0, -0.75, 2.25, 0.20),
        ("MAGER", 1.0, 0.45, 2.75, 0.14),
        ("MAGER", 1.0, 1.15, 2.05, 0.12),
        # Underweight and increasing adiposity both raise risk. Additional
        # curvature at high BMI is modest relative to established disease.
        ("BMI", -1.0, -1.05, 0.95, 0.35),
        ("BMI", 1.0, -0.35, 3.75, 0.12),
        ("BMI", 1.0, 1.00, 2.40, 0.06),
        # No previous live birth: +0.22. One or two prior live births:
        # reference. Thereafter: +0.05 per birth, capped at +0.25.
        ("PRIORLIVE", -1.0, -0.10, live_step, 0.22 / live_step),
        ("PRIORLIVE", 1.0, 0.65, 5.0 * live_step, 0.05 / live_step),
        # Prior fetal death: +0.36 for the first, then +0.12 for each of
        # the next two. Prior terminations get much smaller increments.
        ("PRIORDEAD", 1.0, -0.08, death_step, 0.36 / death_step),
        ("PRIORDEAD", 1.0, 5.82, 2.0 * death_step, 0.12 / death_step),
        ("PRIORTERM", 1.0, -0.48, term_step, 0.08 / term_step),
        ("PRIORTERM", 1.0, -0.48 + term_step,
         3.0 * term_step, 0.06 / term_step),
        # The binary features have very different standardized spacings.
        # These slopes give +1.08 and +1.12 for an actual absent-to-present
        # transition, approximately a tripling of baseline odds.
        ("RF_PDIAB", 1.0, -0.11, diabetes_step, 1.08 / diabetes_step),
        ("RF_PHYPE", 1.0, -0.17, hypertension_step, 1.12 / hypertension_step),
    ]

    # Replace the imputed median's contribution by a small unknown-state
    # contribution. These are deliberately weak priors for missingness;
    # missing disease indicators do not imply confirmed disease.
    missing_states = {
        "BMI": (-0.20, 0.10),
        "PRIORLIVE": (-0.10, 0.10),
        "PRIORDEAD": (-0.08, 0.01),
        "PRIORTERM": (-0.48, 0.05),
        "RF_PDIAB": (-0.11, 0.025),
        "RF_PHYPE": (-0.17, 0.040),
    }

    hidden = 2 * len(ramps)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)

    # A plausible low-risk intercept, used only to set the score's origin.
    # It is not an empirically calibrated probability estimate.
    b[positive] = -2.50
    median_effects = {name: 0.0 for name in missing_states}

    for k, (name, direction, threshold, width, slope) in enumerate(ramps):
        first = 2 * k
        W1[first:first + 2, idx[name]] = direction
        b1[first] = -direction * threshold
        b1[first + 1] = -direction * threshold - width
        W2[positive, first] = slope
        W2[positive, first + 1] = -slope
        if name in missing_states:
            median, _ = missing_states[name]
            median_effects[name] += slope * np.clip(
                direction * (median - threshold), 0.0, width
            )

    for name, (_, unknown_effect) in missing_states.items():
        W0[positive, idx["missing__" + name]] = (
            unknown_effect - median_effects[name]
        )

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
