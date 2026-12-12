"""A hand-specified, bounded chronological-age clock for blood methylation.

No coefficients are learned. Beta anchors come from the ranges in TASK.md;
directions and relative weights reflect established blood age markers.
"""

import numpy as np


# (probe, beta at the young anchor, beta at the old anchor, ensemble weight)
# Adjacent FHL2 probes share a total weight of 0.22. Other ELOVL2 and KLF14
# probes are omitted to avoid giving correlated neighboring sites extra votes.
_MARKERS = (
    ("cg16867657", 0.39, 0.80, 0.42),  # ELOVL2: strongest individual marker
    ("cg06639320", 0.30, 0.67, 0.12),  # FHL2
    ("cg22454769", 0.26, 0.75, 0.10),  # FHL2
    ("cg07553761", 0.14, 0.46, 0.12),  # TRIM59
    ("cg10501210", 0.96, 0.33, 0.08),  # C1orf132 / MIR29B2CHG: decreases
    ("cg14361627", 0.10, 0.36, 0.06),  # KLF14
    ("cg17861230", 0.14, 0.45, 0.04),  # PDE4C
    ("cg09809672", 0.73, 0.36, 0.04),  # EDARADD: decreases
    ("cg02228185", 0.92, 0.57, 0.02),  # ASPA: decreases
)

_YOUNG_ANCHOR = 15.0
_OLD_ANCHOR = 90.0
_MIN_AGE = 15.0
_MAX_AGE = 94.0


def build(features, classes):
    """Return deterministic NumPy weights in the supplied feature order."""
    if len(classes) != 1:
        raise ValueError("This model predicts one chronological-age target.")
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique.")

    w0 = np.zeros((1, len(features)), dtype=np.float64)
    intercept = _YOUNG_ANCHOR
    age_span = _OLD_ANCHOR - _YOUNG_ANCHOR
    for name, young_beta, old_beta, share in _MARKERS:
        coefficient = share * age_span / (old_beta - young_beta)
        w0[0, idx[name]] = coefficient
        intercept -= coefficient * young_beta

    b = np.array([intercept], dtype=np.float64)

    # For s = w0 @ x + b:
    # s + relu(15 - s) - relu(s - 94) = clip(s, 15, 94).
    # Clip after averaging so opposing marker errors can cancel first.
    w1 = np.vstack((-w0[0], w0[0]))
    b1 = np.array([_MIN_AGE - intercept, intercept - _MAX_AGE],
                  dtype=np.float64)
    w2 = np.array([[1.0, -1.0]], dtype=np.float64)
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
