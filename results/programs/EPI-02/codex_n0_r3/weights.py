"""Hand-specified blood methylation score for current tobacco smoking.

All biological directions, reference beta values, scales, and strengths below
are fixed prior choices. No parameters are estimated from samples.
"""

import numpy as np


# (CpG, direction, approximate never-smoker beta, typical smoking shift,
#  relative strength). Direction -1 means smoking-associated hypomethylation.
# References and shifts are deliberately approximate biological anchors, not
# estimates of either cohort's mean or variance.
_PRIMARY = ("cg05575921", -1.0, 0.860, 0.150, 0.500)
_SECONDARY = (
    # Additional AHRR sites share a modest budget because they are correlated.
    ("cg23576855", -1.0, 0.770, 0.200, 0.045),
    ("cg21161138", -1.0, 0.780, 0.100, 0.025),
    ("cg26703534", -1.0, 0.680, 0.055, 0.010),
    ("cg25648203", -1.0, 0.860, 0.085, 0.010),
    # F2RL3 and the replicated chromosome 2 ALPPL2-associated region.
    ("cg03636183", -1.0, 0.750, 0.105, 0.130),
    ("cg21566642", -1.0, 0.530, 0.105, 0.075),
    ("cg05951221", -1.0, 0.460, 0.095, 0.045),
    ("cg01940273", -1.0, 0.690, 0.090, 0.040),
    # Chromosome 6 smoking signal and GPR15.
    ("cg06126421", -1.0, 0.840, 0.130, 0.065),
    ("cg19859270", -1.0, 0.945, 0.035, 0.035),
    # GFI1: reduced total weight for correlated and exposure-history signals.
    ("cg09935388", -1.0, 0.870, 0.130, 0.020),
    ("cg18146737", -1.0, 0.910, 0.160, 0.010),
    ("cg12876356", -1.0, 0.860, 0.160, 0.008),
    ("cg18316974", -1.0, 0.920, 0.110, 0.007),
    # MYO1G has the opposite direction and only a small auxiliary weight.
    ("cg12803068", +1.0, 0.810, 0.095, 0.010),
    ("cg22132788", +1.0, 0.890, 0.055, 0.005),
)

_LOWER = -1.0
_UPPER = 2.0
_THRESHOLD_FRACTION = 0.40
_LOGIT_SCALE = 8.0


def build(features, classes):
    """Return deterministic numpy weights in the supplied feature/class order.

    Site evidence is direction * (beta - reference) / typical_shift.
    cg05575921 stays linear. Each secondary site's evidence is clipped to
    [-1, 2] using two ReLU units. The resulting score increases monotonically
    with each site's established smoking-associated methylation change.
    """
    if len(features) != len(set(features)):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"never_smoker", "current_smoker"}:
        raise ValueError("Expected never_smoker and current_smoker classes")

    idx = {name: i for i, name in enumerate(features)}
    current = classes.index("current_smoker")
    never = classes.index("never_smoker")
    sites = (_PRIMARY,) + _SECONDARY
    missing = [site[0] for site in sites if site[0] not in idx]
    if missing:
        raise ValueError("Missing required smoking CpGs: " + ", ".join(missing))

    n_features = len(features)
    n_hidden = 2 * len(_SECONDARY)
    linear = np.zeros(n_features, dtype=np.float64)
    hidden_output = np.zeros(n_hidden, dtype=np.float64)
    W1 = np.zeros((n_hidden, n_features), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)

    total_strength = sum(site[4] for site in sites)
    intercept = -_THRESHOLD_FRACTION * total_strength

    name, direction, reference, shift, strength = _PRIMARY
    linear[idx[name]] = strength * direction / shift
    intercept -= strength * direction * reference / shift

    for k, (name, direction, reference, shift, strength) in enumerate(_SECONDARY):
        lo_unit = 2 * k
        hi_unit = lo_unit + 1
        slope = direction / shift
        offset = -direction * reference / shift
        W1[lo_unit, idx[name]] = slope
        W1[hi_unit, idx[name]] = slope
        b1[lo_unit] = offset - _LOWER
        b1[hi_unit] = offset - _UPPER
        # clip(z, L, U) = L + relu(z - L) - relu(z - U).
        hidden_output[lo_unit] = strength
        hidden_output[hi_unit] = -strength
        intercept += strength * _LOWER

    # Symmetric logits preserve the intended current-minus-never score.
    W0 = np.zeros((2, n_features), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)
    W0[current] = 0.5 * _LOGIT_SCALE * linear
    W0[never] = -W0[current]
    b[current] = 0.5 * _LOGIT_SCALE * intercept
    b[never] = -b[current]
    W2[current] = 0.5 * _LOGIT_SCALE * hidden_output
    W2[never] = -W2[current]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
