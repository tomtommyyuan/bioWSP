import numpy as np

# Expected asinh(v/5) level of each marker in each gated population (hand-written from
# known bone-marrow immunophenotypes). Markers not listed for a class take DEFAULT[marker],
# which is shared by all classes so it adds nothing to the decision.
NEG = 0.3
DEFAULT = {
    "CD45RA": 1.5, "CD133": NEG, "CD19": NEG, "CD22": NEG, "CD11b": NEG, "CD4": NEG,
    "CD8": NEG, "CD34": NEG, "Flt3": 0.5, "CD20": NEG, "CXCR4": 2.5, "CD235ab": NEG,
    "CD45": 4.5, "CD123": NEG, "CD321": 2.5, "CD14": NEG, "CD33": NEG, "CD47": 3.5,
    "CD11c": NEG, "CD7": NEG, "CD15": NEG, "CD16": NEG, "CD44": 4.5, "CD38": 2.5,
    "CD13": NEG, "CD3": NEG, "CD61": NEG, "CD117": NEG, "CD49d": 3.5, "HLA-DR": 0.8,
    "CD64": NEG, "CD41": NEG,
}

PROFILE = {
    "CD34+CD38lo_HSCs": dict(CD34=4.0, CD38=1.0, CD133=2.9, CD117=2.6, CD45=3.7, CD45RA=1.3,
                             **{"HLA-DR": 3.8}, CD33=1.8, CD13=1.9, CD123=0.8, Flt3=1.5,
                             CD7=0.7),
    "CD34+CD38+CD123-_HSPCs": dict(CD34=4.0, CD38=3.8, CD133=2.5, CD117=2.8, CD45=3.8,
                                   CD45RA=1.5, **{"HLA-DR": 4.0}, CD33=2.0, CD13=2.0,
                                   CD123=0.7, Flt3=1.5, CD7=0.6),
    "CD34+CD38+CD123+_HSPCs": dict(CD34=4.0, CD38=3.8, CD133=2.5, CD117=2.5, CD45=3.8,
                                   CD45RA=2.0, **{"HLA-DR": 4.0}, CD33=2.3, CD13=2.2,
                                   CD123=3.0, Flt3=2.0, CD64=0.6),
    "Pro_B_cells": dict(CD34=3.5, CD19=3.0, CD22=2.0, CD38=4.0, CD45=3.5, CD45RA=2.0,
                        **{"HLA-DR": 4.0}, CD133=1.5, CD117=0.5, CXCR4=3.5, CD44=3.5,
                        CD123=0.5, Flt3=1.2),
    "Pre_B_cells": dict(CD19=3.5, CD22=2.5, CD20=1.0, CD38=4.0, CD45=3.6, CD45RA=1.5,
                        **{"HLA-DR": 4.0}, CXCR4=3.5, CD44=2.5),
    "Mature_B_cells": dict(CD19=4.0, CD20=4.5, CD22=3.5, CD38=2.5, CD45=4.8, CD45RA=4.0,
                           **{"HLA-DR": 5.0}, CXCR4=3.0, CD44=4.0, CD11c=0.8),
    "Plasma_B_cells": dict(CD38=5.5, CD19=2.0, CD20=0.3, CD22=0.5, CD45=3.5, CD45RA=0.8,
                           **{"HLA-DR": 2.0}, CXCR4=3.5, CD44=4.8, CD49d=4.0),
    "CD4_T_cells": dict(CD3=4.5, CD4=3.5, CD7=3.5, CD45=5.2, CD45RA=2.5, CD38=1.5,
                        **{"HLA-DR": 0.6}),
    "CD8_T_cells": dict(CD3=4.5, CD8=4.5, CD7=3.5, CD45=5.2, CD45RA=3.5, CD38=1.8,
                        **{"HLA-DR": 0.8}, CD11b=0.7, CD16=0.4),
    "CD16-_NK_cells": dict(CD7=4.0, CD45RA=3.5, CD38=3.5, CD11b=1.5, CD8=1.0, CD11c=1.3,
                           CD16=0.7, CD45=5.0, **{"HLA-DR": 0.8}, CD3=0.3),
    "CD16+_NK_cells": dict(CD7=3.8, CD45RA=4.0, CD38=3.2, CD11b=2.5, CD8=1.5, CD11c=2.0,
                           CD16=4.5, CD45=5.0, **{"HLA-DR": 0.6}, CD3=0.3),
    "pDCs": dict(CD123=5.0, **{"HLA-DR": 4.5}, CD45RA=3.5, CD4=2.5, CD33=1.3, CD38=3.0,
                 CD7=1.2, Flt3=2.0, CD45=4.5),
    "Monocytes": dict(CD14=4.0, CD33=4.5, CD11b=4.0, CD11c=4.0, CD13=4.0, CD64=3.5,
                      **{"HLA-DR": 4.5}, CD4=2.0, CD45=5.0, CD44=5.0, CD38=2.5, CD15=1.5,
                      CD16=1.0, CD123=1.8, CD45RA=1.0, Flt3=1.5),
    "Basophils": dict(CD123=4.5, **{"HLA-DR": 0.3}, CD33=3.0, CD11b=2.5, CD38=3.5, CD13=2.5,
                      CD45=4.2, CD45RA=1.5, CD11c=1.5, CXCR4=3.0, CD44=5.0, CD4=0.5),
}

# Inverse within-class variance per marker (shared across classes -> linear discriminant).
# Down-weight markers whose levels I am less sure of or that vary a lot within populations.
SD_DEFAULT = 0.8
SD = {"CD45RA": 1.1, "CXCR4": 1.3, "Flt3": 1.2, "CD44": 1.2, "CD45": 1.0, "CD49d": 1.3,
      "CD321": 1.5, "CD47": 1.5, "CD13": 1.0, "CD11c": 1.0, "CD15": 1.0, "CD64": 1.0,
      "CD7": 0.9, "CD22": 1.0, "CD20": 0.6, "CD38": 0.7, "CD123": 0.7, "CD16": 0.7}

COUNTS = {"CD34+CD38lo_HSCs": 250, "CD34+CD38+CD123-_HSPCs": 1229,
          "CD34+CD38+CD123+_HSPCs": 122, "Pro_B_cells": 310, "Pre_B_cells": 2783,
          "Mature_B_cells": 4200, "Plasma_B_cells": 87, "CD4_T_cells": 8235,
          "CD8_T_cells": 6903, "CD16-_NK_cells": 1303, "CD16+_NK_cells": 470, "pDCs": 580,
          "Monocytes": 4988, "Basophils": 261}
PRIOR_SCALE = 0.5   # partial prior: macro-F1 rewards rare classes, so only half the log-prior


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    cidx = {c: k for k, c in enumerate(classes)}
    K, M = len(classes), len(features)

    mu = np.zeros((K, M))
    for c, k in cidx.items():
        prof = PROFILE[c]
        for m, j in idx.items():
            mu[k, j] = prof.get(m, DEFAULT[m])
    w = np.array([1.0 / SD.get(m, SD_DEFAULT) ** 2 for m in features])

    W0 = mu * w[None, :]
    b = -0.5 * (mu ** 2 * w[None, :]).sum(1)
    tot = sum(COUNTS.values())
    b = b + PRIOR_SCALE * np.array([np.log(COUNTS[c] / tot) for c in classes])

    # Hidden ReLU "gate vetoes": soft hard-gates that penalise a class when the defining
    # marker of its gate is clearly on the wrong side.
    units = []  # (marker, sign, threshold, {class: weight})
    stem = ["CD34+CD38lo_HSCs", "CD34+CD38+CD123-_HSPCs", "CD34+CD38+CD123+_HSPCs", "Pro_B_cells"]
    nonstem = [c for c in classes if c not in stem]
    tcl = ["CD4_T_cells", "CD8_T_cells"]
    bcl = ["Pro_B_cells", "Pre_B_cells", "Mature_B_cells"]
    V = 4.0
    # relu(thr - x): marker is low
    units.append(("CD34", -1, 2.0, {c: -V for c in stem}))
    units.append(("CD34", +1, 2.8, {c: -V for c in nonstem}))
    units.append(("CD3", -1, 2.0, {c: -V for c in tcl}))
    units.append(("CD3", +1, 2.8, {c: -V for c in classes if c not in tcl}))
    units.append(("CD19", -1, 1.8, {c: -V for c in bcl}))
    units.append(("CD19", +1, 2.0, {c: -2 * V for c in stem[:3]}))
    units.append(("CD123", -1, 2.5, {"pDCs": -V, "Basophils": -V}))
    units.append(("HLA-DR", -1, 2.5, {"pDCs": -V, "Monocytes": -V, "Mature_B_cells": -V}))
    units.append(("HLA-DR", +1, 2.0, {"Basophils": -V}))
    units.append(("CD14", -1, 1.8, {"Monocytes": -V}))
    units.append(("CD8", -1, 2.2, {"CD8_T_cells": -V}))
    units.append(("CD4", -1, 2.0, {"CD4_T_cells": -V}))

    H = len(units)
    W1 = np.zeros((H, M)); b1 = np.zeros(H); W2 = np.zeros((K, H))
    for h, (m, s, thr, cw) in enumerate(units):
        W1[h, idx[m]] = s
        b1[h] = -s * thr
        for c, v in cw.items():
            W2[cidx[c], h] = v

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
