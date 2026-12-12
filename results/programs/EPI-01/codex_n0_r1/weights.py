"""Hand-specified chronological-age model for blood methylation.

All constants are fixed biological priors or the marginal beta ranges supplied
in TASK.md. No parameters are estimated by this module.
"""

import numpy as np


# Probe, supplied beta 1st percentile, supplied beta 99th percentile,
# manually selected share of the final age estimate.
# Adjacent probes share a locus-level budget because they are redundant.
_AGE_PROBES = (
    ("cg16867657", 0.39, 0.80, 0.520),  # ELOVL2: strongest primary marker
    ("cg24724428", 0.09, 0.45, 0.050),  # ELOVL2
    ("cg21572722", 0.32, 0.56, 0.030),  # ELOVL2
    ("cg06639320", 0.30, 0.67, 0.080),  # FHL2
    ("cg22454769", 0.26, 0.75, 0.070),  # FHL2
    ("cg07553761", 0.14, 0.46, 0.080),  # TRIM59
    ("cg14361627", 0.10, 0.36, 0.025),  # KLF14
    ("cg08097417", 0.12, 0.31, 0.025),  # KLF14
)

# Remembered three-CpG blood-age equation, used only as a modest prior.
# Beta values are fractions, not percentages. These constants are not fitted
# here; assay differences are one reason to give this component only 12%.
_THREE_SITE_SHARE = 0.120
_THREE_SITE_INTERCEPT = 38.0
_THREE_SITE_COEFFICIENTS = (
    ("cg02228185", -26.4),   # ASPA: decreases with age
    ("cg25809905", -23.7),   # ITGA2B: decreases with age
    ("cg17861230", 164.7),   # PDE4C: increases with age
)

# An assumed age scale for the supplied marginal beta intervals, not observed
# age/beta pairs. The lower anchor allows some endpoint noise below the youngest
# age; the upper anchor represents the old tail rather than the absolute max.
_ANCHOR_YOUNG = 12.0
_ANCHOR_OLD = 90.0
_MIN_AGE = 15.0
_MAX_AGE = 94.0


def build(features, classes):
    """Return a deterministic affine age estimate with two bounding ReLUs."""
    if len(classes) != 1:
        raise ValueError("Expected one chronological-age target")
    if len(features) != 63 or len(set(features)) != 63:
        raise ValueError("Expected 63 distinct CpG feature names")

    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=np.float64)
    intercept = 0.0

    for name, low_beta, high_beta, share in _AGE_PROBES:
        slope = (_ANCHOR_OLD - _ANCHOR_YOUNG) / (high_beta - low_beta)
        w[idx[name]] += share * slope
        intercept += share * (_ANCHOR_YOUNG - slope * low_beta)

    intercept += _THREE_SITE_SHARE * _THREE_SITE_INTERCEPT
    for name, coefficient in _THREE_SITE_COEFFICIENTS:
        w[idx[name]] += _THREE_SITE_SHARE * coefficient

    # z + relu(15-z) - relu(z-94) == clip(z, 15, 94).
    # The optional hidden layer enforces known target support only.
    return {
        "W0": w.reshape(1, -1),
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.stack((-w, w)),
        "b1": np.array([_MIN_AGE - intercept, intercept - _MAX_AGE],
                       dtype=np.float64),
        "W2": np.array([[1.0, -1.0]], dtype=np.float64),
    }
