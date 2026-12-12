import numpy as np

# Hand-set linear discriminant (shared-variance Gaussian, "LDA-like") for nucleus type.
# Every number below is a guess from H&E cytology, not fitted to data.
#
# Per class: a guessed typical value of each measurement.
# Per feature: a guessed within-class spread and a "trust" factor that shrinks
# features that are redundant with others (correlated) or unstable across hospitals.

CLASS_MEANS = {
    #                major  minor  ecc   solid  circ   h_mean h_sd  e_mean grad  dfrac blobs contr ring_h ring_e
    "epithelial": [8.4, 5.7, 0.70, 0.957, 0.905, 0.44, 0.19, 0.10, 0.38, 0.48, 1.15, 0.32, 0.19, 0.105],
    "lymphocyte": [5.9, 4.5, 0.56, 0.966, 0.940, 0.62, 0.17, 0.11, 0.46, 0.50, 1.05, 0.29, 0.23, 0.085],
    "neutrophil": [8.8, 7.0, 0.55, 0.955, 0.910, 0.37, 0.24, 0.17, 0.48, 0.35, 1.60, 0.45, 0.15, 0.120],
    "macrophage": [10.5, 7.5, 0.66, 0.950, 0.890, 0.34, 0.22, 0.15, 0.38, 0.40, 1.30, 0.38, 0.14, 0.120],
}

FEATS = ["major_axis_um", "minor_axis_um", "eccentricity", "solidity", "circularity",
         "h_od_mean", "h_od_sd", "e_od_mean", "h_od_gradient", "dark_fraction",
         "dark_blobs", "dark_contrast", "ring_h_od_mean", "ring_e_od_mean"]

# guessed pooled within-class standard deviation
SD = [1.8, 1.1, 0.15, 0.018, 0.06, 0.15, 0.06, 0.06, 0.15, 0.12, 0.6, 0.12, 0.10, 0.05]
# trust / decorrelation shrinkage
TRUST = [0.6, 0.6, 0.5, 0.6, 0.5, 0.6, 0.4, 0.4, 0.4, 0.4, 0.7, 0.4, 0.4, 0.5]

# training class counts (from TASK.md) and how much of the log prior to apply
COUNTS = {"epithelial": 10549, "lymphocyte": 10901, "neutrophil": 523, "macrophage": 405}
PRIOR_STRENGTH = 0.5
# extra hand bias per class
EXTRA_BIAS = {"epithelial": 0.0, "lymphocyte": 0.0, "neutrophil": -0.7, "macrophage": -2.5}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    total = sum(COUNTS.values())
    for c, cname in enumerate(classes):
        m = np.array(CLASS_MEANS[cname], dtype=float)
        sd = np.array(SD, dtype=float)
        t = np.array(TRUST, dtype=float)
        w = t * m / sd ** 2
        for f, fname in enumerate(FEATS):
            W0[c, idx[fname]] = w[f]
        b[c] = -0.5 * np.sum(t * m ** 2 / sd ** 2) + PRIOR_STRENGTH * np.log(COUNTS[cname] / total) + EXTRA_BIAS[cname]
    return {"W0": W0, "b": b}
