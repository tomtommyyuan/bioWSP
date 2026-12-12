import numpy as np

# Hand-set linear discriminant (Gaussian naive Bayes with a shared, per-feature within-class SD).
# For every feature we write down, from H&E morphology knowledge, the typical value of each class
# (epithelial, lymphocyte, neutrophil, macrophage), a within-class SD, and a reliability factor r
# (< 1 to discount features that are correlated with others or vary a lot between hospitals).
# logit_k = sum_f r_f * [ mu_kf * x_f / sd_f^2 - 0.5 * mu_kf^2 / sd_f^2 ] + offset_k
# which is linear in x. area and perimeter are left out (size is carried by the two axes).

#            feature           epi    lymph  neut   mac    sd     r
PROTOTYPES = [
    ("major_axis_um",    9.5,   5.6,   7.5,   8.0,   2.0,   0.5),
    ("minor_axis_um",    6.3,   4.4,   5.0,   5.6,   1.3,   0.5),
    ("eccentricity",     0.72,  0.58,  0.70,  0.72,  0.15,  0.4),
    ("solidity",         0.955, 0.966, 0.930, 0.945, 0.02,  0.6),
    ("circularity",      0.88,  0.93,  0.82,  0.87,  0.06,  0.4),
    ("h_od_mean",        0.42,  0.65,  0.58,  0.42,  0.18,  0.6),
    ("h_od_sd",          0.19,  0.17,  0.21,  0.17,  0.07,  0.3),
    ("e_od_mean",        0.10,  0.10,  0.14,  0.11,  0.06,  0.5),
    ("h_od_gradient",    0.36,  0.50,  0.50,  0.33,  0.15,  0.4),
    ("dark_fraction",    0.48,  0.50,  0.40,  0.48,  0.12,  0.4),
    ("dark_blobs",       1.3,   1.05,  2.0,   1.2,   0.7,   0.8),
    ("dark_contrast",    0.30,  0.30,  0.45,  0.28,  0.13,  0.5),
    ("ring_h_od_mean",   0.22,  0.24,  0.20,  0.13,  0.12,  0.7),
    ("ring_e_od_mean",   0.10,  0.08,  0.13,  0.12,  0.05,  0.5),
]
PROTO_CLASSES = ["epithelial", "lymphocyte", "neutrophil", "macrophage"]

# Class offsets: the rare classes are ~2% each, but macro F1 rewards predicting them, so the
# prior penalty is only a fraction of log(prior ratio) (log(0.023/0.47) ~ -3).
OFFSETS = {"epithelial": 0.0, "lymphocyte": 0.0, "neutrophil": -1.0, "macrophage": -0.3}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cpos = {c: j for j, c in enumerate(PROTO_CLASSES)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for k, c in enumerate(classes):
        j = cpos[c]
        for row in PROTOTYPES:
            name, mus, sd, r = row[0], row[1:5], row[5], row[6]
            mu = mus[j]
            W0[k, idx[name]] += r * mu / sd ** 2
            b[k] += -0.5 * r * mu ** 2 / sd ** 2
        b[k] += OFFSETS[c]
    return {"W0": W0, "b": b}
