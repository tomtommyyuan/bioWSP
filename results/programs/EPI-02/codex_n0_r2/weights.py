"""Hand-specified blood methylation score for current smoking.

No parameters are learned. The beta intervals are supplied in TASK.md;
the directions and relative importance are biological prior judgments.
"""

import numpy as np


# (CpG, direction of methylation change in smokers, low beta, high beta,
#  share of the total evidence weight)
# Nearby probes share a locus-level weight instead of each receiving the
# full weight of an independent biomarker.
_MARKERS = (
    # AHRR: 48%, led by the particularly reproducible cg05575921 signal.
    ("cg05575921", -1, 0.50, 0.89, 0.400),
    ("cg23576855", -1, 0.33, 0.84, 0.050),
    ("cg21161138", -1, 0.58, 0.83, 0.030),
    # The smoking-associated region near ALPPL2 on chromosome 2: 18%.
    ("cg21566642", -1, 0.28, 0.57, 0.100),
    ("cg05951221", -1, 0.22, 0.51, 0.040),
    ("cg01940273", -1, 0.45, 0.74, 0.040),
    # F2RL3: 10%; the chromosome 6 region near IER3: 8%.
    ("cg03636183", -1, 0.46, 0.78, 0.100),
    ("cg06126421", -1, 0.50, 0.90, 0.080),
    # GFI1: 8% across four correlated probes.
    ("cg18146737", -1, 0.52, 0.97, 0.015),
    ("cg12876356", -1, 0.44, 0.93, 0.015),
    ("cg18316974", -1, 0.61, 0.97, 0.015),
    ("cg09935388", -1, 0.46, 0.92, 0.035),
    # GPR15: 5%; modest weight because cell composition also contributes.
    ("cg19859270", -1, 0.85, 0.97, 0.050),
    # MYO1G: 3%; methylation increases with smoking at these sites.
    ("cg22132788", +1, 0.76, 0.98, 0.010),
    ("cg12803068", +1, 0.62, 0.98, 0.020),
)

_EVIDENCE_MIN = -0.25
_EVIDENCE_MAX = 1.25
_SMOKING_THRESHOLD = 0.30


def build(features, classes):
    """Return constant weights in the caller's feature and class order.

    For each hypomethylated marker, evidence is (high - beta)/(high - low).
    For each hypermethylated marker, it is (beta - low)/(high - low).
    Each evidence value is clipped to [-0.25, 1.25], so the score is linear
    throughout the supplied typical beta intervals. The final score is the
    weighted sum of the evidence values minus a heuristic threshold.
    """
    if len(features) != 63 or len(set(features)) != 63:
        raise ValueError("Expected 63 distinct CpG feature names")
    if len(classes) != 2 or set(classes) != {"never_smoker", "current_smoker"}:
        raise ValueError("Expected never_smoker and current_smoker classes")

    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    absent = [name for name, *_ in _MARKERS if name not in feature_index]
    if absent:
        raise ValueError("Missing required smoking markers: " + ", ".join(absent))

    n_hidden = 2 * len(_MARKERS)
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)
    W2 = np.zeros((2, n_hidden), dtype=np.float64)

    smoker = class_index["current_smoker"]
    never = class_index["never_smoker"]
    total_weight = sum(marker[4] for marker in _MARKERS)
    constant = _EVIDENCE_MIN * total_weight - _SMOKING_THRESHOLD
    b[smoker] = constant / 2.0
    b[never] = -constant / 2.0

    for k, (name, direction, low, high, weight) in enumerate(_MARKERS):
        column = feature_index[name]
        slope = direction / (high - low)
        offset = high / (high - low) if direction < 0 else -low / (high - low)
        first = 2 * k
        second = first + 1

        # clip(z, L, U) = L + relu(z - L) - relu(z - U).
        W1[first, column] = slope
        W1[second, column] = slope
        b1[first] = offset - _EVIDENCE_MIN
        b1[second] = offset - _EVIDENCE_MAX
        W2[smoker, first] = weight / 2.0
        W2[smoker, second] = -weight / 2.0
        W2[never, first] = -weight / 2.0
        W2[never, second] = weight / 2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
