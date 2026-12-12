"""Hand-written classifier for the Levine_13dim bone-marrow populations.

Model idea: a robust naive-Bayes classifier.  For every class k and marker m I write down,
from immunophenotyping knowledge, the expected asinh(v/5) level mu[k,m] and a spread s[k,m].
The per-marker log-likelihood is a Gaussian with an outlier floor
    f_km(x) = log( exp(-(x-mu)^2 / (2 s^2)) + exp(-FLOOR) ) - log(s)
and the class score is sum_m f_km(x_m) + ALPHA * log(prior_k).
Each f_km is a 1-D function, so it is represented exactly by a piecewise-linear interpolant
on fixed knots: the hidden layer holds relu(x_m - knot) units (shared by all classes), W2 holds
the slope changes, W0 the leftmost slope and b the intercepts.  No fitting: all numbers below
are typed constants, and the interpolation is a deterministic rule.
"""
import numpy as np

FLOOR = 5.0      # max penalty (in log units) a single marker can contribute
ALPHA = 0.5      # partial class-prior weight (macro-F1 trade-off)

MARKERS = ["CD45", "CD45RA", "CD19", "CD11b", "CD4", "CD8", "CD34",
           "CD20", "CD33", "CD123", "CD38", "CD90", "CD3"]

# Expected levels (asinh(v/5)), marker order as MARKERS.
#            CD45 45RA CD19 11b  CD4  CD8  CD34 CD20 CD33 123  CD38 CD90 CD3
PROTO = {
    "HSC":               [3.5, 0.3, 0.0, 0.0, 0.2, 0.0, 4.0, 0.0, 1.0, 1.0, 0.7, 2.0, 0.0],
    "MPP":               [3.5, 0.3, 0.0, 0.0, 0.2, 0.0, 4.0, 0.0, 1.0, 1.0, 0.7, 0.3, 0.0],
    "CMP":               [3.5, 0.4, 0.0, 0.0, 0.2, 0.0, 3.8, 0.0, 1.8, 1.8, 3.0, 0.2, 0.0],
    "GMP":               [3.7, 2.0, 0.0, 0.2, 0.3, 0.0, 3.6, 0.0, 2.8, 2.5, 3.2, 0.1, 0.0],
    "MEP":               [3.3, 0.2, 0.0, 0.0, 0.1, 0.0, 3.5, 0.0, 0.8, 0.3, 3.0, 0.1, 0.0],
    "Pre-B_I":           [3.8, 1.0, 2.5, 0.0, 0.0, 0.0, 3.5, 0.2, 0.2, 0.3, 4.0, 0.2, 0.0],
    "Pre-B_II":          [4.0, 1.5, 3.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.2, 0.2, 4.0, 0.0, 0.0],
    "Immature_B":        [4.5, 2.5, 3.2, 0.0, 0.0, 0.0, 0.0, 2.7, 0.2, 0.2, 3.6, 0.0, 0.0],
    "Mature_CD38mid_B":  [5.0, 3.5, 3.3, 0.2, 0.0, 0.0, 0.0, 4.0, 0.2, 0.2, 2.5, 0.0, 0.0],
    "Mature_CD38lo_B":   [5.0, 3.5, 3.3, 0.2, 0.0, 0.0, 0.0, 4.0, 0.2, 0.2, 1.0, 0.0, 0.0],
    "Plasma_cell":       [3.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.3, 5.5, 0.0, 0.0],
    "Naive_CD4+_T":      [5.3, 3.5, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 4.0],
    "Mature_CD4+_T":     [5.3, 0.9, 0.0, 0.2, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 4.0],
    "Naive_CD8+_T":      [5.3, 3.5, 0.0, 0.0, 0.3, 4.5, 0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 4.0],
    "Mature_CD8+_T":     [5.3, 1.0, 0.0, 0.5, 0.3, 4.5, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 4.0],
    "NK":                [5.2, 3.5, 0.0, 1.5, 0.2, 1.0, 0.0, 0.0, 0.3, 0.3, 2.8, 0.0, 0.0],
    "Plasmacytoid_DC":   [4.5, 3.5, 0.0, 0.0, 2.5, 0.0, 0.5, 0.0, 0.8, 4.8, 3.5, 0.0, 0.0],
    "Myelocyte":         [4.0, 0.5, 0.0, 2.5, 0.3, 0.0, 0.0, 0.0, 2.3, 0.5, 2.0, 0.0, 0.0],
    "CD11b-_Monocyte":   [4.8, 1.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 4.0, 1.5, 2.5, 0.0, 0.0],
    "CD11bmid_Monocyte": [4.8, 1.0, 0.0, 2.3, 2.3, 0.0, 0.0, 0.0, 4.2, 1.5, 2.5, 0.0, 0.0],
    "CD11bhi_Monocyte":  [4.8, 1.0, 0.0, 3.8, 2.5, 0.0, 0.0, 0.0, 4.3, 1.3, 2.3, 0.0, 0.0],
    "Erythroblast":      [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    "Megakaryocyte":     [2.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.5, 0.3, 0.8, 0.0, 0.0],
}

# Spread overrides (default: 0.6 for negative levels <= 0.5, 0.9 otherwise).
SPREAD = {
    "HSC":               {"CD90": 1.0, "CD33": 0.9, "CD123": 0.9, "CD38": 0.8},
    "MPP":               {"CD33": 0.9, "CD123": 0.9, "CD38": 0.8, "CD90": 0.6},
    "CMP":               {"CD33": 0.9, "CD123": 0.9},
    "GMP":               {"CD45RA": 1.1},
    "MEP":               {"CD33": 0.8},
    "Pre-B_I":           {"CD45RA": 1.1, "CD19": 1.0},
    "Pre-B_II":          {"CD45RA": 1.1},
    "Immature_B":        {"CD45RA": 1.1},
    "Mature_CD38mid_B":  {"CD38": 0.7},
    "Mature_CD38lo_B":   {"CD38": 0.8},
    "Plasma_cell":       {"CD19": 1.3, "CD45": 1.1, "CD45RA": 0.9},
    "Naive_CD4+_T":      {"CD38": 1.0},
    "Mature_CD4+_T":     {"CD38": 1.0, "CD45RA": 0.9},
    "Naive_CD8+_T":      {"CD38": 1.0},
    "Mature_CD8+_T":     {"CD38": 1.0, "CD45RA": 1.0, "CD11b": 1.0},
    "NK":                {"CD11b": 1.3, "CD8": 1.3, "CD45RA": 1.0, "CD38": 1.1},
    "Plasmacytoid_DC":   {"CD4": 1.0, "CD33": 0.9, "CD38": 1.0},
    "Myelocyte":         {"CD11b": 1.2, "CD33": 1.0, "CD38": 1.1, "CD45": 1.0},
    "CD11b-_Monocyte":   {"CD45RA": 1.2, "CD4": 1.1, "CD123": 1.0, "CD38": 1.1, "CD11b": 0.7},
    "CD11bmid_Monocyte": {"CD45RA": 1.2, "CD4": 1.1, "CD123": 1.0, "CD38": 1.1, "CD11b": 0.7},
    "CD11bhi_Monocyte":  {"CD45RA": 1.2, "CD4": 1.1, "CD123": 1.0, "CD38": 1.1, "CD11b": 0.8},
    "Erythroblast":      {"CD45": 0.8, "CD38": 1.2},
    "Megakaryocyte":     {"CD45": 1.2, "CD38": 1.2, "CD33": 0.8},
}

# Test-set population sizes (from TASK.md), used only as a soft prior.
COUNTS = {
    "HSC": 105, "MPP": 61, "CMP": 101, "GMP": 29, "MEP": 77, "Pre-B_I": 96, "Pre-B_II": 397,
    "Immature_B": 201, "Mature_CD38mid_B": 243, "Mature_CD38lo_B": 3119, "Plasma_cell": 187,
    "Naive_CD4+_T": 2795, "Mature_CD4+_T": 5585, "Naive_CD8+_T": 3825, "Mature_CD8+_T": 3129,
    "NK": 1545, "Plasmacytoid_DC": 117, "Myelocyte": 1210, "CD11b-_Monocyte": 365,
    "CD11bmid_Monocyte": 511, "CD11bhi_Monocyte": 2711, "Erythroblast": 4812,
    "Megakaryocyte": 1473,
}

KNOTS5 = [0.5, 1.25, 2.0, 3.0, 4.0]
KNOTS4 = [0.5, 1.5, 2.75, 4.0]
Z_LO, Z_HI = -0.5, 5.5
FEW_KNOT_MARKERS = {"CD90", "CD3"}


def loglik(x, mu, s):
    return np.log(np.exp(-(x - mu) ** 2 / (2.0 * s * s)) + np.exp(-FLOOR)) - np.log(s)


def build(features, classes):
    C, M = len(classes), len(features)
    mu = np.zeros((C, M))
    sd = np.zeros((C, M))
    for ci, c in enumerate(classes):
        for mi, m in enumerate(features):
            v = PROTO[c][MARKERS.index(m)]
            mu[ci, mi] = v
            sd[ci, mi] = SPREAD.get(c, {}).get(m, 0.6 if v <= 0.5 else 0.9)

    W0 = np.zeros((C, M))
    b = np.zeros(C)
    W1_rows, b1, W2_cols = [], [], []
    for mi, m in enumerate(features):
        knots = KNOTS4 if m in FEW_KNOT_MARKERS else KNOTS5
        nodes = np.array([Z_LO] + knots + [Z_HI])
        f = loglik(nodes[None, :], mu[:, mi:mi + 1], sd[:, mi:mi + 1])   # (C, nodes)
        slopes = np.diff(f, axis=1) / np.diff(nodes)[None, :]             # (C, segments)
        # segment 0 covers (-inf, knot0]; segment j covers [knot_{j-1}, knot_j]; last to +inf
        W0[:, mi] = slopes[:, 0]
        b += f[:, 0] - slopes[:, 0] * nodes[0]
        for j, k in enumerate(knots):
            row = np.zeros(M)
            row[mi] = 1.0
            W1_rows.append(row)
            b1.append(-k)
            W2_cols.append(slopes[:, j + 1] - slopes[:, j])

    prior = np.array([COUNTS[c] for c in classes], dtype=float)
    b += ALPHA * np.log(prior / prior.sum())

    return {
        "W0": W0, "b": b,
        "W1": np.array(W1_rows), "b1": np.array(b1), "W2": np.array(W2_cols).T,
    }
