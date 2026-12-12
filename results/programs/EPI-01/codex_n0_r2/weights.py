"""A deterministic, manually specified blood methylation age model.

No coefficients are estimated from samples. The beta endpoints below are
the marginal 1st/99th percentiles supplied in TASK.md, not age-labelled
observations. Their use as calibration anchors is an explicit assumption.
"""

import numpy as np


# CpG, younger beta anchor, older beta anchor, share of the final prediction.
# Correlated sites share a gene-level allocation rather than each receiving
# the weight of an independent marker. Shares sum to one.
_MARKERS = (
    ("cg16867657", 0.39, 0.80, 0.420),  # ELOVL2: strongest primary marker
    ("cg24724428", 0.09, 0.45, 0.070),  # ELOVL2
    ("cg21572722", 0.32, 0.56, 0.030),  # ELOVL2
    ("cg06639320", 0.30, 0.67, 0.060),  # FHL2
    ("cg22454769", 0.26, 0.75, 0.090),  # FHL2
    ("cg07553761", 0.14, 0.46, 0.100),  # TRIM59
    ("cg17861230", 0.14, 0.45, 0.090),  # PDE4C
    ("cg14361627", 0.10, 0.36, 0.040),  # KLF14
    ("cg08097417", 0.12, 0.31, 0.010),  # KLF14
    ("cg02228185", 0.92, 0.57, 0.035),  # ASPA: decreases with age
    ("cg09809672", 0.73, 0.36, 0.030),  # EDARADD: decreases with age
    ("cg25809905", 0.78, 0.49, 0.025),  # ITGA2B: decreases with age
)

_YOUNG_ANCHOR_AGE = 15.0
_OLD_ANCHOR_AGE = 90.0
_MIN_AGE = 15.0
_MAX_AGE = 94.0


def build(features, classes):
    """Return weights for W0 @ x + b + W2 @ relu(W1 @ x + b1)."""
    if len(features) != 63 or len(classes) != 1:
        raise ValueError("Expected 63 CpG features and one age target")
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")

    hidden = 2 * len(_MARKERS)
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    b = np.array([_MIN_AGE], dtype=np.float64)
    w1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = np.zeros((1, hidden), dtype=np.float64)

    for k, (name, young_beta, old_beta, share) in enumerate(_MARKERS):
        j = idx[name]
        slope = (_OLD_ANCHOR_AGE - _YOUNG_ANCHOR_AGE) / (
            old_beta - young_beta
        )
        intercept = _YOUNG_ANCHOR_AGE - slope * young_beta

        # clip(age_proxy, 15, 94) = 15 + relu(age_proxy - 15)
        #                                      - relu(age_proxy - 94).
        # The weighted average therefore stays inside the known age range.
        lo, hi = 2 * k, 2 * k + 1
        w1[lo, j] = slope
        w1[hi, j] = slope
        b1[lo] = intercept - _MIN_AGE
        b1[hi] = intercept - _MAX_AGE
        w2[0, lo] = share
        w2[0, hi] = -share

    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
