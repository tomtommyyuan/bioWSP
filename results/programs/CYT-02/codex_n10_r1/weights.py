"""Hand-written immunophenotype gates; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    hinges = {}
    contributions = []

    def hinge(marker, threshold):
        key = (marker, float(threshold))
        if key not in hinges:
            hinges[key] = len(hinges)
        return hinges[key]

    def interval(row, marker, lower, upper, strength):
        # Negative distance outside a biologically plausible expression interval.
        # relu(t-x) = relu(x-t) - x + t.
        if lower is not None:
            h = hinge(marker, lower)
            w0[row, index[marker]] += strength
            bias[row] -= strength * lower
            contributions.append((row, h, -strength))
        if upper is not None:
            contributions.append((row, hinge(marker, upper), -strength))

    strengths = {
        "CD3": 2.0, "CD19": 1.8, "CD20": 1.3, "CD34": 1.5,
        "CD33": 1.3, "CD123": 1.2, "CD45": 1.0,
        "CD4": 1.2, "CD8": 1.2, "CD38": 1.2,
        "CD45RA": 1.1, "CD90": 1.0, "CD11b": 1.0,
    }
    negative = (None, 1.0)
    default = {m: negative for m in ("CD3", "CD19", "CD20", "CD34", "CD33", "CD123")}
    default["CD3"] = (None, 2.0)
    default["CD45"] = (2.5, None)
    phenotypes = {}

    stem = dict(CD34=(3.0, None), CD45=(1.2, 3.8), CD3=(None, 3.0),
                CD33=(None, None), CD123=(None, None),
                CD38=(None, 4.5), CD45RA=(None, 1.2),
                CD11b=negative)
    phenotypes["HSC"] = dict(stem, CD90=(0.5, None))
    phenotypes["MPP"] = dict(stem, CD90=(None, 0.5))
    progenitor = dict(stem, CD38=(4.5, None), CD90=(None, None), CD123=(None, 1.2))
    phenotypes["MEP"] = dict(progenitor, CD123=(1.2, None), CD33=(None, None))
    phenotypes["GMP"] = dict(progenitor, CD123=(None, 2.2), CD34=(2.0, None),
                             CD33=(None, 1.5), CD38=(5.0, None), CD45=(1.2, 3.8),
                             CD45RA=(2.5, None), CD11b=(None, 0.5))
    phenotypes["CMP"] = progenitor.copy()

    b_cell = dict(CD19=(1.8, None), CD11b=negative)
    phenotypes["Pre-B_I"] = dict(b_cell, CD34=(2.8, None), CD19=(1.5, None),
                                 CD20=(None, 1.2), CD38=(2.2, 6.3), CD45=(None, 3.5))
    phenotypes["Pre-B_II"] = dict(b_cell, CD20=(None, 0.8), CD38=(3.5, 5.8))
    phenotypes["Immature_B"] = dict(b_cell, CD19=(1.2, None), CD20=(None, 0.5),
                                    CD38=(None, 3.5), CD45=(0.5, None), CD3=(None, 3.0))
    phenotypes["Mature_CD38mid_B"] = dict(b_cell, CD20=(1.0, None), CD38=(4.3, 5.8))
    phenotypes["Mature_CD38lo_B"] = dict(b_cell, CD20=(1.0, None), CD38=(None, 4.3))
    phenotypes["Plasma_cell"] = dict(CD19=(None, 2.5), CD45=(None, None), CD3=(None, 3.0),
                                     CD34=(None, 1.5), CD38=(5.8, None), CD45RA=negative, CD11b=negative)

    for lineage in ("CD4", "CD8"):
        other = "CD8" if lineage == "CD4" else "CD4"
        t_cell = {"CD3": (2.5, None), lineage: (2.0, None), other: negative,
                  "CD11b": negative}
        phenotypes["Naive_" + lineage + "+_T"] = dict(t_cell, CD45RA=(2.1, None))
        phenotypes["Mature_" + lineage + "+_T"] = dict(t_cell, CD45RA=(None, 2.1))

    phenotypes["NK"] = dict(CD11b=(0.5, None), CD45RA=(2.1, None), CD4=(None, 1.5))
    phenotypes["Plasmacytoid_DC"] = dict(CD123=(4.0, None), CD4=(2.2, None),
                                         CD45RA=(1.8, None), CD38=(2.2, None),
                                         CD11b=negative, CD33=(None, 1.5))
    phenotypes["Myelocyte"] = dict(CD33=(None, 2.5), CD11b=(None, 1.2),
                                   CD4=(None, 2.0), CD8=(None, 2.0), CD45=(0.9, 3.5), CD3=(None, 3.0),
                                   CD123=(None, 2.2), CD45RA=(None, 1.2))
    monocyte = dict(CD33=(2.0, None), CD4=(1.2, None), CD123=(None, 2.2))
    phenotypes["CD11b-_Monocyte"] = dict(monocyte, CD11b=(None, 0.8))
    phenotypes["CD11bmid_Monocyte"] = dict(monocyte, CD11b=(0.8, 2.3))
    phenotypes["CD11bhi_Monocyte"] = dict(monocyte, CD11b=(2.3, None))
    red = dict(CD4=(None, 2.0), CD8=(None, 2.0), CD11b=negative)
    phenotypes["Erythroblast"] = dict(red, CD45=(None, 0.9), CD3=(0.5, 3.0))
    phenotypes["Megakaryocyte"] = dict(red, CD45=(None, 0.9), CD3=(None, 0.5))

    for name, row in class_index.items():
        gates = dict(default)
        gates.update(phenotypes[name])
        for marker, (lower, upper) in gates.items():
            strength = strengths[marker]
            if name == "Plasma_cell" and marker == "CD19":
                strength = 0.6
            interval(row, marker, lower, upper, strength)

    w1 = np.zeros((len(hinges), len(features)), dtype=float)
    b1 = np.zeros(len(hinges), dtype=float)
    w2 = np.zeros((len(classes), len(hinges)), dtype=float)
    for (marker, threshold), h in hinges.items():
        w1[h, index[marker]] = 1.0
        b1[h] = -threshold
    for row, h, coefficient in contributions:
        w2[row, h] += coefficient
    assert 1 <= len(hinges) <= 64
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
