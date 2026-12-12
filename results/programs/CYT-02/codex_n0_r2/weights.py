"""Fixed, hand-written immunophenotype rules for the Levine 13-marker panel.

All thresholds are on the supplied asinh(signal / 5) scale.  No fitting,
population frequencies, file access, randomness, or external state is used.
Each logit is minus a weighted sum of soft phenotype violations.  A soft
positive gate is clip((x - lo) / (hi - lo), 0, 1), implemented using two
ReLUs.  Identical marker/threshold hinges are shared by all classes.
"""

import numpy as np


# Thresholds reflect negative, dim, positive, and bright expression.  The
# gaps between different intensity gates provide flat acceptable ranges.
# Marker-specific scales are deliberately assumed, rather than estimated.
_GATES = {
    "CD45_detect": ("CD45", 0.5, 1.5),
    "CD45_pos": ("CD45", 1.5, 3.5),
    "CD45_bright": ("CD45", 2.5, 4.5),
    "CD45RA": ("CD45RA", 0.6, 2.6),
    "CD19": ("CD19", 0.4, 2.4),
    "CD11b_pos": ("CD11b", 0.6, 1.8),
    "CD11b_high": ("CD11b", 2.6, 3.8),
    "CD4": ("CD4", 0.5, 2.5),
    "CD8": ("CD8", 0.5, 2.5),
    "CD34": ("CD34", 0.5, 2.5),
    "CD20": ("CD20", 0.6, 2.4),
    "CD33_pos": ("CD33", 0.5, 2.5),
    "CD33_bright": ("CD33", 1.5, 3.5),
    "CD123_pos": ("CD123", 0.3, 1.5),
    "CD123_bright": ("CD123", 1.9, 3.5),
    "CD38_mid": ("CD38", 0.9, 1.7),
    "CD38_pos": ("CD38", 1.3, 2.9),
    "CD38_high": ("CD38", 2.9, 3.7),
    "CD38_plasma": ("CD38", 3.9, 5.1),
    "CD90": ("CD90", 0.3, 1.7),
    "CD3": ("CD3", 0.5, 2.5),
}


def build(features, classes):
    """Return the exact matrices of a deterministic soft-gating classifier.

    A rule (gate, True, weight) penalizes absence of the marker by
    weight * (1 - gate).  False instead penalizes its presence.  Larger
    weights encode more diagnostic markers, not measured effect sizes.
    """
    features = list(features)
    classes = list(classes)
    feature_idx = {name: i for i, name in enumerate(features)}
    if len(feature_idx) != len(features) or len(set(classes)) != len(classes):
        raise ValueError("Feature and class names must be unique")
    expected_features = {marker for marker, _, _ in _GATES.values()}
    if set(features) != expected_features:
        raise ValueError("Expected the 13 named surface markers")

    # Shared lineage requirements.  CD33 is intentionally unrestricted in
    # progenitors, CD34 is unrestricted in the B-cell base, and CD8/CD11b
    # are unrestricted in NK cells: their expression can be physiological.
    stem = [
        ("CD34", True, 7.0),
        ("CD3", False, 5.0),
        ("CD19", False, 5.0),
        ("CD20", False, 3.0),
        ("CD11b_pos", False, 2.0),
        ("CD4", False, 1.0),
        ("CD8", False, 1.5),
    ]
    b_cell = [
        ("CD19", True, 6.0),
        ("CD3", False, 5.0),
        ("CD33_pos", False, 3.0),
        ("CD11b_pos", False, 2.0),
        ("CD4", False, 1.2),
        ("CD8", False, 1.2),
        ("CD123_bright", False, 1.0),
        ("CD45RA", True, 1.2),
        ("CD45_pos", True, 0.5),
        ("CD38_plasma", False, 1.5),
    ]
    t_cell = [
        ("CD3", True, 6.5),
        ("CD19", False, 4.5),
        ("CD20", False, 2.0),
        ("CD34", False, 4.0),
        ("CD33_pos", False, 3.0),
        ("CD123_bright", False, 1.0),
        ("CD45_pos", True, 0.75),
    ]
    myeloid_exclusions = [
        ("CD3", False, 5.0),
        ("CD19", False, 4.5),
        ("CD20", False, 3.0),
        ("CD34", False, 4.5),
        ("CD8", False, 1.0),
        ("CD123_bright", False, 1.5),
    ]
    monocyte = myeloid_exclusions + [
        ("CD33_bright", True, 5.0),
        ("CD4", True, 2.4),
        ("CD45_pos", True, 1.0),
        ("CD45RA", False, 0.7),
    ]
    nonlymphoid_low_cd45 = [
        ("CD3", False, 5.0),
        ("CD19", False, 5.0),
        ("CD20", False, 3.0),
        ("CD34", False, 5.0),
        ("CD33_pos", False, 4.0),
        ("CD123_pos", False, 2.0),
        ("CD4", False, 2.0),
        ("CD8", False, 2.0),
        ("CD11b_pos", False, 2.0),
        ("CD45RA", False, 2.0),
        ("CD45_pos", False, 4.0),
    ]

    rules = {}

    # The conventional CD34+ progenitor hierarchy: CD38/CD90 for HSC/MPP;
    # CD123 and CD45RA separate the CD38+ myeloid progenitors.
    early_stem = stem + [
        ("CD38_pos", False, 3.0),
        ("CD45RA", False, 2.0),
        ("CD123_pos", False, 0.7),
    ]
    rules["HSC"] = early_stem + [("CD90", True, 2.5)]
    rules["MPP"] = early_stem + [("CD90", False, 2.5)]
    myeloid_progenitor = stem + [
        ("CD38_pos", True, 3.0),
        ("CD90", False, 0.8),
    ]
    rules["CMP"] = myeloid_progenitor + [
        ("CD123_pos", True, 2.5),
        ("CD45RA", False, 2.5),
    ]
    rules["GMP"] = myeloid_progenitor + [
        ("CD123_pos", True, 2.5),
        ("CD45RA", True, 2.5),
    ]
    rules["MEP"] = myeloid_progenitor + [
        ("CD123_pos", False, 2.5),
        ("CD45RA", False, 2.5),
    ]

    # B development: loss of CD34, gain of CD20, then decreasing CD38.
    pre_b = b_cell + [
        ("CD20", False, 3.0),
        ("CD38_high", True, 2.5),
    ]
    rules["Pre-B_I"] = pre_b + [("CD34", True, 3.5)]
    rules["Pre-B_II"] = pre_b + [("CD34", False, 3.5)]
    later_b = b_cell + [
        ("CD34", False, 3.5),
        ("CD20", True, 3.0),
    ]
    rules["Immature_B"] = later_b + [("CD38_high", True, 2.5)]
    rules["Mature_CD38mid_B"] = later_b + [
        ("CD38_mid", True, 2.5),
        ("CD38_high", False, 2.5),
    ]
    rules["Mature_CD38lo_B"] = later_b + [("CD38_mid", False, 2.5)]
    rules["Plasma_cell"] = [
        ("CD38_plasma", True, 7.0),
        ("CD3", False, 5.0),
        ("CD34", False, 5.0),
        ("CD20", False, 3.0),
        ("CD33_pos", False, 2.5),
        ("CD11b_pos", False, 2.0),
        ("CD123_pos", False, 1.0),
        ("CD4", False, 1.0),
        ("CD8", False, 1.0),
        ("CD45RA", False, 2.0),
        ("CD45_bright", False, 1.0),
        # Normal marrow plasma cells commonly retain CD19, but this is
        # deliberately weak so a CD19-negative plasma cell remains possible.
        ("CD19", True, 0.4),
    ]

    # The label definitions are approximated by CD45RA positivity for naive
    # T cells; the panel contains no CCR7 or CD45RO measurement.
    for lineage, opposite in (("CD4", "CD8"), ("CD8", "CD4")):
        subtype = t_cell + [
            (lineage, True, 3.0),
            (opposite, False, 3.0),
        ]
        rules["Naive_" + lineage + "+_T"] = subtype + [
            ("CD45RA", True, 2.5),
        ]
        rules["Mature_" + lineage + "+_T"] = subtype + [
            ("CD45RA", False, 2.5),
        ]

    # With no CD56/CD16, NK identification uses lineage exclusion plus
    # bright CD45 and CD45RA.  Neither CD8 nor CD11b is required to be low.
    rules["NK"] = [
        ("CD3", False, 5.5),
        ("CD19", False, 5.0),
        ("CD20", False, 3.0),
        ("CD34", False, 5.0),
        ("CD33_pos", False, 3.5),
        ("CD123_pos", False, 2.0),
        ("CD4", False, 2.5),
        ("CD45_bright", True, 2.0),
        ("CD45RA", True, 2.5),
    ]
    rules["Plasmacytoid_DC"] = [
        ("CD123_bright", True, 5.5),
        ("CD4", True, 2.0),
        ("CD45RA", True, 1.5),
        ("CD38_pos", True, 0.75),
        ("CD45_pos", True, 0.75),
        ("CD3", False, 5.0),
        ("CD19", False, 4.5),
        ("CD20", False, 3.0),
        ("CD34", False, 4.5),
        ("CD11b_pos", False, 3.0),
        ("CD8", False, 1.0),
    ]

    # CD4 and stronger CD33 support monocytes over granulocytic precursors.
    rules["Myelocyte"] = myeloid_exclusions + [
        ("CD33_pos", True, 5.0),
        ("CD11b_pos", True, 1.0),
        ("CD4", False, 2.4),
        ("CD45RA", False, 1.5),
        ("CD45_pos", True, 0.5),
        ("CD45_bright", False, 0.5),
        ("CD38_pos", True, 0.5),
    ]
    rules["CD11b-_Monocyte"] = monocyte + [
        ("CD11b_pos", False, 2.5),
    ]
    rules["CD11bmid_Monocyte"] = monocyte + [
        ("CD11b_pos", True, 2.5),
        ("CD11b_high", False, 2.5),
    ]
    rules["CD11bhi_Monocyte"] = monocyte + [
        ("CD11b_high", True, 2.5),
    ]

    # This is the least specific separation available in the panel.  The
    # assumed erythroid pattern is low CD45/low CD38; the megakaryocytic
    # pattern permits modest CD45 and intermediate CD38.  These are weak
    # surrogate phenotypes without CD235a, CD41, CD61, or cell size.
    rules["Erythroblast"] = nonlymphoid_low_cd45 + [
        ("CD45_detect", False, 0.7),
        ("CD38_pos", False, 2.5),
    ]
    rules["Megakaryocyte"] = nonlymphoid_low_cd45 + [
        ("CD45_detect", True, 0.4),
        ("CD38_pos", True, 2.5),
        ("CD38_plasma", False, 3.0),
    ]

    if set(classes) != set(rules):
        raise ValueError("Expected the 23 named cell populations")

    # Compile the written rules into the required single-hidden-layer model.
    # r(x) = [relu(x-lo) - relu(x-hi)] / (hi-lo), with no unbounded tail.
    hinge_idx = {}
    for marker, low, high in _GATES.values():
        for threshold in (low, high):
            key = (marker, threshold)
            if key not in hinge_idx:
                hinge_idx[key] = len(hinge_idx)
    hidden = len(hinge_idx)
    if not 1 <= hidden <= 64:
        raise ValueError("Hidden layer exceeds the allowed size")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((len(classes), hidden), dtype=np.float64)

    for (marker, threshold), unit in hinge_idx.items():
        W1[unit, feature_idx[marker]] = 1.0
        b1[unit] = -threshold
    for row, cell_class in enumerate(classes):
        for gate, positive, weight in rules[cell_class]:
            marker, low, high = _GATES[gate]
            if positive:
                b[row] -= weight
            coefficient = (weight if positive else -weight) / (high - low)
            W2[row, hinge_idx[(marker, low)]] += coefficient
            W2[row, hinge_idx[(marker, high)]] -= coefficient

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
