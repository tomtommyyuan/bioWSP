import numpy as np


def build(features, classes):
    """Return fixed, hand-written weights for FEV1 change in millilitres.

    Each term is coefficient * (clip(x, lower, upper) - reference).
    References are the standardized medians supplied in TASK.md. There is
    no estimation, data access, randomness, or dependence on classes.
    """
    idx = {name: i for i, name in enumerate(features)}

    # name, reference, lower, upper, mL per standardized input unit
    # These coefficients are conservative physiological judgments, not fits.
    terms = (
        ("age_years",                 0.16, -1.86,  1.61, -22.0),
        ("sex_code",                 -0.79, -0.79,  1.27,  -4.0),
        ("height_cm",                -0.05, -2.05,  2.21,   8.0),
        ("baseline_fev1_ml",          -0.02, -1.98,  2.37, -12.0),
        ("baseline_fvc_ml",           -0.02, -1.94,  2.33,  32.0),
        ("baseline_pef_ml_s",         -0.03, -2.12,  2.25,  -5.0),
        ("baseline_fef25_75_ml_s",    -0.15, -1.30,  2.00, -14.0),
        ("baseline_fev1_fvc",          0.15, -1.80,  1.91, -36.0),
        ("wheeze_past_year",          -0.54, -0.54,  1.86,  10.0),
    )

    # clip(x, lo, hi) = lo + relu(x - lo) - relu(x - hi).
    # Two hidden units per term implement this identity exactly.
    hidden = 2 * len(terms)
    W0 = np.zeros((1, len(features)), dtype=np.float64)
    b = np.array([143.0], dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((1, hidden), dtype=np.float64)

    for j, (name, reference, lower, upper, coefficient) in enumerate(terms):
        k = 2 * j
        W1[k:k + 2, idx[name]] = 1.0
        b1[k] = -lower
        b1[k + 1] = -upper
        W2[0, k] = coefficient
        W2[0, k + 1] = -coefficient
        b[0] += coefficient * (lower - reference)

    # Smoking effects are uncertain after accounting for age and spirometry.
    # Both smoking fields and their missingness indicators have zero weights.
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
