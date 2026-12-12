"""Hand-set fuzzy immunophenotype scores; no estimation or training."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    # Each pair of ReLUs is a bounded marker-positivity ramp. Bounding
    # contributions keeps a very bright shared marker from defining lineage.
    ramps = {
        "CD19": (0.5, 2.5),
        "CD22": (0.5, 2.5),
        "CD20": (0.5, 4.0),
        "CD3": (1.0, 2.5),
        "CD4": (0.5, 2.0),
        "CD8": (0.7, 3.0),
        "CD7": (0.5, 2.5),
        "CD16": (0.5, 2.5),
        "CD34": (0.4, 2.0),
        "CD38": (1.0, 3.0),
        "CD123": (0.3, 2.0),
        "HLA-DR": (1.2, 3.2),
        "CD14": (0.5, 2.5),
        "CD64": (0.5, 2.5),
        "CD33": (0.5, 2.5),
        "CD11b": (0.5, 2.5),
        "CD11c": (0.5, 2.5),
        "CD117": (0.5, 2.5),
        "CD133": (0.5, 2.5),
        "CD45RA": (0.5, 2.5),
        "CD45": (2.0, 4.5),
        "CD38_bright": (4.5, 6.5),
        "CD38_Bstage": (2.5, 5.0),
        "CD123_progenitor": (0.7, 2.7),
        "CD123_DC": (1.0, 3.0),
    }
    # Bias and coefficients are explicit biological rules. In particular,
    # CD34/CD38/CD123 separate progenitors; CD34/CD20 separate B stages;
    # CD3 separates T from NK; HLA-DR separates pDCs from basophils.
    scores = {
        "CD34+CD38lo_HSCs": (-6.3, {
            "CD34": 12, "CD133": 1, "CD117": 0.4, "CD38": -3,
            "CD19": -4, "CD22": -3, "CD3": -4, "CD7": -1, "CD14": -4, "CD64": -2,
            "CD11b": -1, "CD33": -0.5,
            "CD123_progenitor": -1.5,
        }),
        "CD34+CD38+CD123-_HSPCs": (-8.8, {
            "CD34": 12, "CD38": 3, "CD123_progenitor": -3,
            "CD133": 0.3, "CD117": 0.7, "CD19": -4, "CD22": -3, "CD3": -4,
            "CD7": -1, "CD14": -4, "CD64": -2,
        }),
        "CD34+CD38+CD123+_HSPCs": (-13, {
            "CD34": 12, "CD38": 3, "CD123_progenitor": 3,
            "CD133": 0.3, "CD117": 0.7, "CD19": -4, "CD22": -3, "CD3": -4,
            "CD7": -1, "CD14": -4, "CD64": -2,
        }),
        "Pro_B_cells": (-13.5, {
            "CD19": 6, "CD22": -1, "CD34": 16, "CD38": 1.5,
            "CD38_Bstage": 1.5,
            "CD45RA": 1, "CD117": -0.5,
            "CD20": -3, "CD3": -4, "CD14": -4, "CD64": -2,
            "CD123": -1,
        }),
        "Pre_B_cells": (-1.8, {
            "CD19": 5, "CD22": 1, "CD38_Bstage": 3.5, "CD34": -2,
            "CD45": -1,
            "CD20": -2, "CD3": -4, "CD14": -4, "CD64": -2,
        }),
        "Mature_B_cells": (-3.5, {
            "CD19": 4, "CD22": 4, "CD20": 4, "CD34": -3,
            "CD45": 2,
            "CD38_Bstage": -3.5, "CD3": -4, "CD14": -4, "CD64": -2,
        }),
        "Plasma_B_cells": (-2.4, {
            "CD38_bright": 10, "CD38": 1, "CD19": 1, "CD22": -0.5,
            "CD20": -4, "CD34": -4, "CD3": -4, "CD7": -3,
            "CD14": -4, "CD64": -2, "CD123": -1, "HLA-DR": -0.5,
        }),
        "CD4_T_cells": (-2, {
            "CD3": 5, "CD4": 3, "CD8": -1, "CD7": 0.5,
            "CD19": -3, "CD34": -3, "CD14": -2, "CD64": -2,
        }),
        "CD8_T_cells": (-2, {
            "CD3": 5, "CD8": 3, "CD4": -1, "CD7": 0.5,
            "CD19": -3, "CD34": -3, "CD14": -2, "CD64": -2,
        }),
        "CD16-_NK_cells": (-1, {
            "CD7": 4, "CD3": -6, "CD19": -4, "CD34": -3,
            "CD14": -3, "CD64": -3, "CD16": -2,
            "CD8": 0.5, "CD45RA": 0.5,
        }),
        "CD16+_NK_cells": (-3.2, {
            "CD7": 4, "CD16": 4, "CD3": -6, "CD19": -4,
            "CD34": -3, "CD14": -3, "CD64": -3,
            "CD8": 0.5, "CD45RA": 0.5,
        }),
        "pDCs": (-5, {
            "CD123_DC": 6, "HLA-DR": 3, "CD4": 1, "CD45RA": 0.5,
            "CD34": -4, "CD19": -4, "CD3": -5, "CD14": -3,
            "CD64": -3, "CD11c": -2, "CD16": -1, "CD7": -1,
            "CD33": -1,
            "CD22": -3,
        }),
        "Monocytes": (-2, {
            "CD14": 3.5, "CD64": 3, "CD33": 2, "CD11b": 1,
            "CD11c": 1, "HLA-DR": 0.5, "CD3": -4, "CD19": -3,
            "CD34": -3, "CD7": -1,
        }),
        "Basophils": (-1.5, {
            "CD123": 4, "HLA-DR": -4, "CD33": 1.5, "CD11b": 0.5,
            "CD34": -3, "CD19": -4, "CD3": -5, "CD14": -3,
            "CD64": -3, "CD7": -1, "CD38": 0.5,
        }),
    }
    names = list(ramps)
    h = 2 * len(names)
    w1 = np.zeros((h, len(features)), dtype=float)
    b1 = np.zeros(h, dtype=float)
    w2 = np.zeros((len(classes), h), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    for j, name in enumerate(names):
        marker = name.split("_")[0]
        low, high = ramps[name]
        w1[2 * j:2 * j + 2, idx[marker]] = 1 / (high - low)
        b1[2 * j] = -low / (high - low)
        b1[2 * j + 1] = -high / (high - low)
        for k, cls in enumerate(classes):
            coefficient = scores[cls][1].get(name, 0.0)
            w2[k, 2 * j] = coefficient
            w2[k, 2 * j + 1] = -coefficient
    for k, cls in enumerate(classes):
        b[k] = scores[cls][0]
    return {"W0": np.zeros((len(classes), len(features))), "b": b,
            "W1": w1, "b1": b1, "W2": w2}
