"""Hand-written blood methylation age model; no fitted parameters."""

import numpy as np


def build(features, classes):
    """Average hand-scaled age markers and bound ages to 15--94 years."""
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros((1, len(features)), dtype=np.float64)
    # (CpG, share, years per beta unit, age intercept). ELOVL2 has
    # the greatest share because its age association is especially strong.
    clocks = [
        ("cg16867657", 0.40, 200.0, -70.0),
        ("cg06639320", 0.10, 200.0, -50.0),
        ("cg22454769", 0.10, 160.0, -26.0),
        ("cg07553761", 0.15, 250.0, -22.5),
        ("cg14361627", 0.05, 300.0, -15.0),
        ("cg09809672", 0.10, -200.0, 160.0),
        ("cg19283806", 0.10, -200.0, 115.0),
    ]
    intercept = 0.0
    for site, share, slope, offset in clocks:
        w[0, idx[site]] += share * slope
        intercept += share * offset

    # A modest, hand-set expansion of the averaged age scale about the
    # supplied mean age, since averaging noisy individual clocks can
    # compress their combined age range.
    age_scale = 1.10
    w *= age_scale
    intercept = 44.6 + age_scale * (intercept - 44.6)
    # A hand-chosen alternative within the uncertainty of the approximate
    # beta-to-age reference anchors; no parameters are estimated from data.
    intercept -= 2.0

    # 15 + relu(raw_age - 15) - relu(raw_age - 94).
    return {
        "W0": np.zeros_like(w),
        "b": np.array([15.0]),
        "W1": np.repeat(w, 2, axis=0),
        "b1": np.array([intercept - 15.0, intercept - 94.0]),
        "W2": np.array([[1.0, -1.0]]),
    }
