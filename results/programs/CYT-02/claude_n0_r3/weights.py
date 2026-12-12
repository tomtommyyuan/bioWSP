import numpy as np

# Hand-written prototype (nearest-centroid / shared-diagonal-Gaussian) classifier.
# Each population gets an expected marker profile on the asinh(v/5) scale, written from
# known immunophenotypes of human bone-marrow populations (Bendall et al. 2011 gating).
# Rough scale: ~0.3 negative, ~1.5 dim, ~2.5-3 intermediate, ~3.5-5 bright.

FEATS = ["CD45", "CD45RA", "CD19", "CD11b", "CD4", "CD8", "CD34",
         "CD20", "CD33", "CD123", "CD38", "CD90", "CD3"]

NEG = 0.3

# Only non-negative markers are listed; everything else defaults to NEG.
PROTO = {
    # CD34+ progenitors: CD45 dim, lineage negative
    "HSC": dict(CD45=3.3, CD34=3.8, CD38=0.8, CD90=2.0, CD33=1.0, CD123=0.8, CD45RA=0.3),
    "MPP": dict(CD45=3.3, CD34=3.8, CD38=1.0, CD90=0.4, CD33=1.0, CD123=0.8, CD45RA=0.4),
    "CMP": dict(CD45=3.5, CD34=3.4, CD38=3.0, CD33=1.6, CD123=2.0, CD45RA=0.4),
    "GMP": dict(CD45=3.8, CD34=3.0, CD38=3.2, CD33=2.2, CD123=2.0, CD45RA=2.5),
    "MEP": dict(CD45=3.2, CD34=3.2, CD38=3.0, CD33=0.8, CD123=0.4, CD45RA=0.3),
    # B lineage
    "Pre-B_I": dict(CD45=3.0, CD34=3.2, CD19=2.6, CD38=3.8, CD45RA=1.2, CD20=0.3),
    "Pre-B_II": dict(CD45=3.5, CD34=0.3, CD19=2.8, CD38=3.8, CD45RA=1.0, CD20=0.6),
    "Immature_B": dict(CD45=4.0, CD19=3.0, CD20=2.6, CD38=3.3, CD45RA=2.5),
    "Mature_CD38mid_B": dict(CD45=4.5, CD19=3.0, CD20=3.6, CD38=2.3, CD45RA=3.5),
    "Mature_CD38lo_B": dict(CD45=4.5, CD19=3.0, CD20=3.6, CD38=0.8, CD45RA=3.5),
    "Plasma_cell": dict(CD45=2.8, CD19=1.0, CD38=5.2, CD45RA=0.3),
    # T cells
    "Naive_CD4+_T": dict(CD45=4.8, CD3=4.0, CD4=3.5, CD45RA=3.2, CD38=2.0),
    "Mature_CD4+_T": dict(CD45=5.0, CD3=4.0, CD4=3.5, CD45RA=0.8, CD38=0.9),
    "Naive_CD8+_T": dict(CD45=4.8, CD3=4.0, CD8=4.2, CD45RA=3.2, CD38=2.0),
    "Mature_CD8+_T": dict(CD45=5.0, CD3=4.0, CD8=4.2, CD45RA=1.3, CD38=1.0, CD11b=0.8),
    # NK / DC
    "NK": dict(CD45=4.8, CD45RA=3.0, CD8=1.2, CD11b=1.5, CD38=2.8),
    "Plasmacytoid_DC": dict(CD45=4.0, CD45RA=2.8, CD4=2.5, CD123=4.0, CD33=0.8, CD38=3.0),
    # Myeloid
    "Myelocyte": dict(CD45=3.8, CD11b=2.3, CD33=2.0, CD38=1.6),
    "CD11b-_Monocyte": dict(CD45=4.5, CD45RA=1.0, CD11b=0.4, CD4=2.0, CD33=3.8, CD123=1.5, CD38=2.5),
    "CD11bmid_Monocyte": dict(CD45=4.6, CD45RA=1.0, CD11b=2.0, CD4=2.0, CD33=3.8, CD123=1.5, CD38=2.4),
    "CD11bhi_Monocyte": dict(CD45=4.7, CD45RA=1.0, CD11b=3.6, CD4=2.0, CD33=3.8, CD123=1.3, CD38=2.2),
    # CD45-negative/dim non-leukocyte lineages
    "Erythroblast": dict(CD45=0.6, CD38=0.8, CD45RA=0.2, CD19=0.2, CD11b=0.2, CD4=0.2,
                         CD8=0.2, CD34=0.2, CD20=0.2, CD33=0.2, CD123=0.2, CD90=0.2, CD3=0.2),
    "Megakaryocyte": dict(CD45=2.2, CD33=0.9, CD38=1.0, CD11b=0.7, CD34=0.5, CD123=0.5,
                          CD4=0.5, CD45RA=0.5, CD90=0.5),
}

# Per-marker spread (shared by all classes). CD45 absolute level is less certain -> wider.
SIGMA = dict(CD45=1.0, CD45RA=0.85, CD19=0.8, CD11b=0.8, CD4=0.8, CD8=0.8, CD34=0.8,
             CD20=0.8, CD33=0.8, CD123=0.8, CD38=0.85, CD90=0.8, CD3=0.8)

# Test-set class sizes (given in TASK.md) for a mild prior.
COUNTS = {"HSC": 105, "MPP": 61, "CMP": 101, "GMP": 29, "MEP": 77, "Pre-B_I": 96,
          "Pre-B_II": 397, "Immature_B": 201, "Mature_CD38mid_B": 243,
          "Mature_CD38lo_B": 3119, "Plasma_cell": 187, "Naive_CD4+_T": 2795,
          "Mature_CD4+_T": 5585, "Naive_CD8+_T": 3825, "Mature_CD8+_T": 3129, "NK": 1545,
          "Plasmacytoid_DC": 117, "Myelocyte": 1210, "CD11b-_Monocyte": 365,
          "CD11bmid_Monocyte": 511, "CD11bhi_Monocyte": 2711, "Erythroblast": 4812,
          "Megakaryocyte": 1473}
PRIOR_WEIGHT = 0.3


def prototypes(features, classes):
    mu = np.full((len(classes), len(features)), NEG, dtype=float)
    for k, c in enumerate(classes):
        for m, f in enumerate(features):
            mu[k, m] = PROTO[c].get(f, NEG)
    return mu


def build(features, classes):
    mu = prototypes(features, classes)
    s2 = np.array([SIGMA[f] ** 2 for f in features])
    W0 = mu / s2[None, :]
    b = -0.5 * np.sum(mu ** 2 / s2[None, :], axis=1)
    n = np.array([COUNTS[c] for c in classes], dtype=float)
    b = b + PRIOR_WEIGHT * np.log(n / n.sum())
    return {"W0": W0.astype(np.float64), "b": b.astype(np.float64)}
