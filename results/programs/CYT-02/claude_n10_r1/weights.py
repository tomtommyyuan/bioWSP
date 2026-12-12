import numpy as np

# Expected marker level (asinh(v/5) scale) of each population, written by hand from
# known immunophenotypes. ~0 = negative, ~1 = dim, ~2-3 = intermediate/positive, 4-5 = bright.
MARKERS = ["CD45", "CD45RA", "CD19", "CD11b", "CD4", "CD8", "CD34", "CD20", "CD33", "CD123", "CD38", "CD90", "CD3"]

PROTO = {
    #                  CD45 45RA CD19 11b  CD4  CD8  CD34 CD20 CD33 123  CD38 CD90 CD3
    "HSC":            [3.4, 0.3, 0.0, 0.0, 0.3, 0.0, 3.6, 0.0, 1.2, 1.5, 3.0, 1.0, 0.0],
    "MPP":            [3.5, 0.3, 0.0, 0.0, 0.3, 0.0, 3.8, 0.0, 1.2, 1.2, 2.5, 0.2, 0.0],
    "CMP":            [3.3, 0.3, 0.0, 0.0, 0.3, 0.0, 3.5, 0.0, 1.0, 0.4, 3.3, 0.2, 0.0],
    "GMP":            [3.8, 2.5, 0.0, 0.0, 0.3, 0.0, 2.5, 0.0, 1.5, 1.5, 3.5, 0.2, 0.0],
    "MEP":            [3.3, 0.4, 0.0, 0.0, 0.3, 0.0, 3.5, 0.0, 1.2, 1.5, 3.3, 0.2, 0.0],
    "Pre-B_I":        [2.8, 1.0, 2.5, 0.0, 0.2, 0.0, 3.0, 0.2, 0.3, 0.3, 4.0, 0.2, 0.0],
    "Pre-B_II":       [3.0, 1.0, 3.0, 0.0, 0.2, 0.0, 0.2, 0.0, 0.3, 0.3, 4.0, 0.2, 0.0],
    "Immature_B":     [2.8, 1.0, 2.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.3, 0.3, 3.0, 0.0, 0.0],
    "Mature_CD38mid_B": [3.8, 2.0, 2.8, 0.2, 0.2, 0.0, 0.0, 2.0, 0.3, 0.3, 3.2, 0.0, 0.0],
    "Mature_CD38lo_B":  [4.2, 2.5, 2.8, 0.2, 0.2, 0.0, 0.0, 2.5, 0.3, 0.3, 2.0, 0.0, 0.0],
    "Plasma_cell":    [2.8, 0.5, 0.7, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5, 0.3, 5.3, 0.0, 0.0],
    "Naive_CD4+_T":   [5.0, 3.0, 0.0, 0.0, 3.0, 0.2, 0.0, 0.0, 0.2, 0.2, 1.0, 0.0, 3.8],
    "Mature_CD4+_T":  [5.0, 1.2, 0.0, 0.3, 3.0, 0.2, 0.0, 0.0, 0.2, 0.2, 0.8, 0.0, 3.8],
    "Naive_CD8+_T":   [5.0, 3.5, 0.0, 0.0, 0.3, 3.5, 0.0, 0.0, 0.2, 0.2, 1.0, 0.0, 3.8],
    "Mature_CD8+_T":  [5.0, 1.2, 0.0, 0.5, 0.3, 3.5, 0.0, 0.0, 0.2, 0.2, 1.0, 0.0, 3.8],
    "NK":             [4.5, 3.0, 0.0, 0.7, 0.3, 0.5, 0.0, 0.2, 0.3, 0.0, 3.2, 0.0, 0.2],
    "Plasmacytoid_DC": [4.0, 3.0, 0.0, 0.0, 3.0, 0.0, 0.3, 0.0, 0.8, 5.0, 3.0, 0.0, 0.0],
    "Myelocyte":      [1.8, 0.3, 0.0, 0.6, 0.3, 0.0, 0.0, 0.0, 0.8, 0.5, 2.0, 0.0, 0.0],
    "CD11b-_Monocyte":  [4.3, 0.8, 0.0, 0.3, 1.5, 0.0, 0.0, 0.0, 3.5, 1.5, 2.0, 0.0, 0.0],
    "CD11bmid_Monocyte": [4.4, 0.8, 0.0, 2.0, 1.5, 0.0, 0.0, 0.0, 3.7, 1.5, 2.0, 0.0, 0.0],
    "CD11bhi_Monocyte":  [4.5, 0.8, 0.0, 3.5, 1.5, 0.0, 0.0, 0.0, 3.8, 1.5, 2.0, 0.0, 0.0],
    "Erythroblast":   [0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 1.5, 0.1, 0.0],
    "Megakaryocyte":  [0.3, 0.1, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.1, 0.1, 0.2, 0.1, 0.0],
}

# Approximate population sizes (from the task description) -> log prior, partially applied.
COUNTS = {
    "HSC": 105, "MPP": 61, "CMP": 101, "GMP": 29, "MEP": 77, "Pre-B_I": 96, "Pre-B_II": 397,
    "Immature_B": 201, "Mature_CD38mid_B": 243, "Mature_CD38lo_B": 3119, "Plasma_cell": 187,
    "Naive_CD4+_T": 2795, "Mature_CD4+_T": 5585, "Naive_CD8+_T": 3825, "Mature_CD8+_T": 3129,
    "NK": 1545, "Plasmacytoid_DC": 117, "Myelocyte": 1210, "CD11b-_Monocyte": 365,
    "CD11bmid_Monocyte": 511, "CD11bhi_Monocyte": 2711, "Erythroblast": 4812, "Megakaryocyte": 1473,
}

# Per-marker noise SD assumed on the asinh scale.
SIGMA = {m: 0.7 for m in MARKERS}
PRIOR_WEIGHT = 1.0


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    C, D = len(classes), len(features)
    mu = np.zeros((C, D))
    for c, name in enumerate(classes):
        p = PROTO[name]
        for j, m in enumerate(MARKERS):
            mu[c, idx[m]] = p[j]
    s2 = np.array([SIGMA[f] ** 2 for f in features])
    # Gaussian discriminant with shared diagonal covariance:
    # logit_c = sum_m (mu_cm x_m - mu_cm^2/2)/s_m^2 + w*log prior_c
    W0 = mu / s2[None, :]
    b = -0.5 * (mu ** 2 / s2[None, :]).sum(1)
    n = np.array([COUNTS[c] for c in classes], float)
    b = b + PRIOR_WEIGHT * np.log(n / n.sum())
    return {"W0": W0.astype(np.float64), "b": b.astype(np.float64)}
