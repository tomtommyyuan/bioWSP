"""Hand-specified blood methylation smoking score; no fitted parameters."""

import numpy as np


# CpG, direction of the smoking effect, supplied beta range, locus weight.
# These are fixed biological choices, not estimates from individual samples.
# Correlated probes share a region's weight rather than each getting full weight.
_MARKERS = (
    # AHRR: 45% of the score, led by the canonical smoking marker.
    ("cg05575921", -1.0, 0.50, 0.89, 0.365),
    ("cg21161138", -1.0, 0.58, 0.83, 0.040),
    ("cg26703534", -1.0, 0.54, 0.72, 0.015),
    ("cg03991871", -1.0, 0.76, 0.96, 0.015),
    ("cg25648203", -1.0, 0.69, 0.91, 0.015),
    # The replicated smoking-associated region at 2q37, near ALPPL2.
    ("cg21566642", -1.0, 0.28, 0.57, 0.120),
    ("cg05951221", -1.0, 0.22, 0.51, 0.050),
    ("cg01940273", -1.0, 0.45, 0.74, 0.050),
    # Independent, well-established hypomethylation signals.
    ("cg03636183", -1.0, 0.46, 0.78, 0.150),  # F2RL3
    ("cg06126421", -1.0, 0.50, 0.90, 0.065),  # 6p21
    # GFI1: multiple correlated sites, with a modest total weight.
    ("cg09935388", -1.0, 0.46, 0.92, 0.020),
    ("cg12876356", -1.0, 0.44, 0.93, 0.015),
    ("cg18146737", -1.0, 0.52, 0.97, 0.0125),
    ("cg18316974", -1.0, 0.61, 0.97, 0.0125),
    # Supporting signals can also reflect blood cell composition.
    ("cg19859270", -1.0, 0.85, 0.97, 0.040),  # GPR15
    ("cg12803068", +1.0, 0.62, 0.98, 0.010),  # MYO1G
    ("cg22132788", +1.0, 0.76, 0.98, 0.005),  # MYO1G
)


def build(features, classes):
    """Return the exact ReLU representation of a bounded weighted score.

    For hypomethylated markers, evidence is (upper - beta) / range;
    for hypermethylated markers, it is (beta - lower) / range.
    Evidence is clipped to [-0.25, 1.25], allowing some cohort shift while
    limiting the influence of extreme values at any single probe.

    score = 10 * (sum(weight * evidence) - 0.27).
    The offset is a heuristic decision threshold, not a fitted calibration.
    """
    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    if len(idx) != len(features) or len(features) != 63:
        raise ValueError("Expected 63 distinct CpG features")
    if len(classes) != 2 or set(classes) != {"never_smoker", "current_smoker"}:
        raise ValueError("Expected never_smoker and current_smoker classes")
    missing = [marker[0] for marker in _MARKERS if marker[0] not in idx]
    if missing:
        raise ValueError("Missing smoking markers: " + ", ".join(missing))

    n_hidden = 2 * len(_MARKERS)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)
    current = class_idx["current_smoker"]
    evidence_low, evidence_high = -0.25, 1.25
    score_scale, decision_threshold = 10.0, 0.27
    b[current] = -score_scale * decision_threshold

    for k, (name, direction, lower, upper, weight) in enumerate(_MARKERS):
        span = upper - lower
        slope = direction / span
        intercept = upper / span if direction < 0.0 else -lower / span
        h = 2 * k
        W1[h, idx[name]] = slope
        W1[h + 1, idx[name]] = slope
        b1[h] = intercept - evidence_low
        b1[h + 1] = intercept - evidence_high
        # clip(e, lo, hi) = lo + relu(e-lo) - relu(e-hi).
        W2[current, h] = score_scale * weight
        W2[current, h + 1] = -score_scale * weight
        b[current] += score_scale * weight * evidence_low

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
