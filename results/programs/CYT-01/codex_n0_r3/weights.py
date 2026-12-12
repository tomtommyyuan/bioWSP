"""Hand-written, bounded immunophenotypic gates for Levine_32dim.

All cutoffs are in asinh(signal / 5) units. No parameters are estimated
from cells. Each logit is a sum of penalties for violating a phenotype,
with small supporting contributions from secondary markers.
"""

import numpy as np


def build(features, classes):
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    if len(fi) != len(features) or len(ci) != len(classes):
        raise ValueError("Feature and class names must be unique")

    # A ramp (marker, lo, hi) is clipped to [0, 1]. Its implementation is
    # (relu(x-lo) - relu(x-hi)) / (hi-lo), sharing hidden units at knots.
    # Secondary markers have deliberately small influence.
    p = {
        "CD3": ("CD3", 0.7, 2.7),
        "CD19": ("CD19", 0.6, 2.4),
        "CD22": ("CD22", 0.6, 2.4),
        "CD4": ("CD4", 0.7, 2.5),
        "CD8": ("CD8", 0.7, 2.7),
        "CD7": ("CD7", 0.8, 2.8),
        "CD14": ("CD14", 0.8, 2.8),
        "CD64": ("CD64", 0.6, 2.4),
        "CD33": ("CD33", 0.6, 2.4),
        "CD11b": ("CD11b", 0.8, 2.8),
        "CD11c": ("CD11c", 0.8, 2.8),
        "CD117": ("CD117", 0.6, 2.2),
        "CD133": ("CD133", 0.6, 2.2),
        "CD13": ("CD13", 0.8, 2.6),
        "CD45_bright": ("CD45", 3.6, 5.2),
        # For a split at t, the lower ramp ends at t and the upper ramp
        # starts at t. Thus one side of the split always has zero cost.
        "CD34_pos": ("CD34", 0.8, 2.0),
        "CD34_high": ("CD34", 2.0, 3.2),
        "CD38_pos": ("CD38", 1.0, 2.3),
        "CD38_high": ("CD38", 2.3, 3.6),
        "CD38_plasma": ("CD38", 3.6, 4.8),
        "CD38_excess": ("CD38", 4.8, 6.0),
        "CD123_pos": ("CD123", 0.3, 1.3),
        "CD123_high": ("CD123", 1.3, 2.3),
        "CD123_bright": ("CD123", 1.3, 3.0),
        "CD20_pos": ("CD20", 0.8, 2.0),
        "CD20_high": ("CD20", 2.0, 3.2),
        "CD16_pos": ("CD16", 0.7, 2.0),
        "CD16_high": ("CD16", 2.0, 3.3),
        "DR_pos": ("HLA-DR", 0.5, 1.7),
        "DR_high": ("HLA-DR", 1.7, 2.9),
    }

    b = np.zeros(len(classes), dtype=np.float64)
    knots = {}
    rows = []
    biases = []
    connections = [dict() for _ in classes]

    def unit(marker, cutoff):
        key = (marker, cutoff)
        if key not in knots:
            index = len(rows)
            knots[key] = index
            row = np.zeros(len(features), dtype=np.float64)
            row[fi[marker]] = 1.0
            rows.append(row)
            biases.append(-cutoff)
        return knots[key]

    def add(label, marker, weight):
        name, lo, hi = p[marker]
        target = connections[ci[label]]
        for cutoff, coefficient in ((lo, weight / (hi - lo)),
                                    (hi, -weight / (hi - lo))):
            j = unit(name, cutoff)
            target[j] = target.get(j, 0.0) + coefficient

    def require(label, marker, weight):
        # Cost weight * (1 - ramp): absence of a required signal.
        b[ci[label]] -= weight
        add(label, marker, weight)

    def exclude(label, marker, weight):
        # Cost weight * ramp: presence of an incompatible signal.
        add(label, marker, -weight)

    hsc = "CD34+CD38lo_HSCs"
    hp_neg = "CD34+CD38+CD123-_HSPCs"
    hp_pos = "CD34+CD38+CD123+_HSPCs"
    pro = "Pro_B_cells"
    pre = "Pre_B_cells"
    mature = "Mature_B_cells"
    plasma = "Plasma_B_cells"
    t4 = "CD4_T_cells"
    t8 = "CD8_T_cells"
    nk_neg = "CD16-_NK_cells"
    nk_pos = "CD16+_NK_cells"
    pdc = "pDCs"
    mono = "Monocytes"
    baso = "Basophils"
    expected = {hsc, hp_neg, hp_pos, pro, pre, mature, plasma,
                t4, t8, nk_neg, nk_pos, pdc, mono, baso}
    if set(classes) != expected:
        raise ValueError("Expected the fourteen specified populations")

    # CD34+ lineage-negative cells; CD19 separates pro-B cells from HSPCs.
    # CD38 and CD123 splits have no uncertainty penalty on their best side,
    # so ambiguous CD123 alone does not push an HSPC into the HSC class.
    for label in (hsc, hp_neg, hp_pos):
        require(label, "CD34_pos", 5.5)
        for marker, weight in (("CD19", 4.8), ("CD3", 5.0),
                               ("CD14", 3.2), ("CD7", 1.0),
                               ("CD20_pos", 1.0), ("CD16_pos", 0.8)):
            exclude(label, marker, weight)
        for marker, weight in (("CD117", 0.20), ("CD133", 0.20),
                               ("CD13", 0.15)):
            add(label, marker, weight)
    exclude(hsc, "CD38_high", 3.0)
    for label in (hp_neg, hp_pos):
        require(label, "CD38_pos", 3.0)
    exclude(hp_neg, "CD123_high", 2.5)
    require(hp_pos, "CD123_pos", 2.5)

    # B-cell maturation: CD34 loss, followed by CD20 acquisition.
    # Very bright CD38 supports terminal plasma-cell differentiation.
    for label in (pro, pre, mature):
        require(label, "CD19", 4.6)
        exclude(label, "CD3", 5.0)
        exclude(label, "CD14", 3.0)
        exclude(label, "CD7", 0.6)
        add(label, "CD22", 0.6)
        add(label, "DR_pos", 0.3)
        b[ci[label]] -= 0.45
        exclude(label, "CD38_excess", 3.0)
    require(pro, "CD34_pos", 3.8)
    for label in (pre, mature):
        exclude(label, "CD34_high", 3.8)
    for label in (pro, pre):
        exclude(label, "CD20_high", 3.0)
        require(label, "CD38_pos", 0.4)
    require(mature, "CD20_pos", 3.0)

    # CD19 is variable on plasma cells. It is supportive, not required.
    require(plasma, "CD38_plasma", 6.0)
    for marker, weight in (("CD20_high", 3.4), ("CD34_high", 3.5),
                           ("CD3", 5.0), ("CD14", 3.5),
                           ("CD7", 2.0), ("CD64", 1.0),
                           ("CD123_bright", 1.5), ("DR_pos", 1.0),
                           ("CD45_bright", 0.45), ("CD22", 0.35)):
        exclude(plasma, marker, weight)
    add(plasma, "CD19", 0.2)

    # CD3 establishes T lineage; relative CD4/CD8 evidence sets the subtype.
    for label, own, other in ((t4, "CD4", "CD8"), (t8, "CD8", "CD4")):
        require(label, "CD3", 5.2)
        require(label, own, 2.2)
        exclude(label, other, 0.8)
        exclude(label, "CD19", 3.4)
        exclude(label, "CD14", 2.8)
        exclude(label, "CD34_high", 2.2)
        add(label, "CD7", 0.3)

    # There is no CD56 in this panel. CD7 with absence of CD3 and of B/
    # myeloid lineage markers supplies the NK gate; CD16 sets the subtype.
    for label in (nk_neg, nk_pos):
        require(label, "CD7", 3.8)
        for marker, weight in (("CD3", 5.4), ("CD19", 3.8),
                               ("CD34_high", 2.8), ("CD14", 3.0),
                               ("CD64", 1.5), ("DR_pos", 0.25),
                               ("CD4", 0.35)):
            exclude(label, marker, weight)
        add(label, "CD8", 0.15)
        add(label, "CD11b", 0.15)
        b[ci[label]] -= 0.15
    exclude(nk_neg, "CD16_high", 2.2)
    require(nk_pos, "CD16_pos", 2.2)

    # Both pDCs and basophils are CD123 bright. HLA-DR distinguishes them.
    require(pdc, "CD123_bright", 4.2)
    require(pdc, "DR_pos", 2.4)
    for marker, weight in (("CD3", 4.0), ("CD19", 2.8),
                           ("CD34_high", 3.2), ("CD14", 3.2),
                           ("CD64", 1.2), ("CD11c", 1.0),
                           ("CD7", 1.2), ("CD33", 0.3)):
        exclude(pdc, marker, weight)
    add(pdc, "CD4", 0.6)
    b[ci[pdc]] -= 0.3

    require(baso, "CD123_bright", 4.6)
    for marker, weight in (("DR_high", 3.6), ("CD34_high", 3.5),
                           ("CD19", 3.5), ("CD3", 4.0),
                           ("CD14", 3.0), ("CD64", 1.5),
                           ("CD7", 1.5), ("CD11c", 0.5)):
        exclude(baso, marker, weight)
    add(baso, "CD33", 0.35)
    add(baso, "CD13", 0.20)
    add(baso, "CD38_pos", 0.15)
    b[ci[baso]] -= 0.35

    # Several myeloid markers share the positive evidence. This allows
    # CD14-low monocytes if CD64, CD33 and CD11b/CD11c support the lineage.
    for marker, weight in (("CD14", 2.6), ("CD64", 1.5),
                           ("CD33", 1.4), ("CD11b", 0.6),
                           ("CD11c", 0.4)):
        require(mono, marker, weight)
    for marker, weight in (("CD3", 4.5), ("CD19", 3.8),
                           ("CD34_high", 3.0), ("CD7", 1.8)):
        exclude(mono, marker, weight)
    add(mono, "CD13", 0.2)
    b[ci[mono]] -= 0.1

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden-layer budget exceeded")
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    for i, target in enumerate(connections):
        for j, coefficient in target.items():
            w2[i, j] = coefficient
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": b,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": w2,
    }
