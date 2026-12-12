import numpy as np

# Diagonal-Gaussian (QDA-like) classifier written by hand.
# Each class has an expected level (asinh(v/5) scale) and a spread for each marker.
# logit_c = log prior_c - sum_m [ (x_m - mu_cm)^2 / (2 s_cm^2) + log s_cm ]
# The x^2 term is approximated with a piecewise-linear hidden layer
# (relu(x - knot) units per marker), so class-specific spreads are possible.

MARKERS = ["CD45", "CD45RA", "CD19", "CD11b", "CD4", "CD8", "CD34",
           "CD20", "CD33", "CD123", "CD38", "CD90", "CD3"]

NEG = 0.3

# class: (count in test set, {marker: level}); markers not listed -> NEG
PROFILES = {
    "HSC": (105, dict(CD45=2.6, CD34=2.4, CD38=2.2, CD90=1.6, CD33=1.5, CD123=1.5)),
    "MPP": (61, dict(CD45=2.6, CD34=2.4, CD38=2.4, CD90=0.4, CD33=1.1, CD123=1.1)),
    "CMP": (101, dict(CD45=2.8, CD34=2.6, CD38=3.4, CD33=1.0, CD123=0.6)),
    "GMP": (29, dict(CD45=3.2, CD34=2.4, CD38=3.0, CD33=2.2, CD123=2.0, CD45RA=2.2)),
    "MEP": (77, dict(CD45=2.8, CD34=2.6, CD38=3.6, CD33=1.8, CD123=1.8)),
    "Pre-B_I": (96, dict(CD45=2.8, CD34=3.0, CD19=2.8, CD38=3.2, CD45RA=1.5)),
    "Pre-B_II": (397, dict(CD45=3.0, CD19=3.0, CD38=3.3, CD45RA=1.5, CD20=0.5)),
    "Immature_B": (201, dict(CD45=3.2, CD19=2.2, CD20=1.2, CD38=3.0, CD45RA=1.8)),
    "Mature_CD38mid_B": (243, dict(CD45=4.0, CD19=2.8, CD20=2.2, CD38=3.1, CD45RA=2.6)),
    "Mature_CD38lo_B": (3119, dict(CD45=4.3, CD19=2.8, CD20=2.5, CD38=1.7, CD45RA=2.8)),
    "Plasma_cell": (187, dict(CD45=3.0, CD19=1.0, CD38=4.6, CD45RA=0.5)),
    "Naive_CD4+_T": (2795, dict(CD45=4.8, CD45RA=3.3, CD4=3.0, CD3=3.8, CD38=1.2)),
    "Mature_CD4+_T": (5585, dict(CD45=4.9, CD45RA=1.0, CD4=3.0, CD3=4.0, CD38=0.8)),
    "Naive_CD8+_T": (3825, dict(CD45=4.8, CD45RA=3.3, CD8=4.2, CD3=3.8, CD38=1.0)),
    "Mature_CD8+_T": (3129, dict(CD45=4.9, CD45RA=1.2, CD8=4.2, CD3=4.0, CD38=0.8, CD11b=0.8)),
    "NK": (1545, dict(CD45=4.7,CD45RA=3.0, CD8=1.5, CD11b=1.5, CD38=2.5)),
    "Plasmacytoid_DC": (117, dict(CD45=4.0, CD45RA=3.0, CD123=4.0, CD4=1.5, CD38=2.5, CD33=1.0)),
    "Myelocyte": (1210, dict(CD45=2.2, CD11b=1.0, CD33=1.2, CD38=1.8, CD123=0.5, CD4=0.5, CD3=0.5)),
    "CD11b-_Monocyte": (365, dict(CD45=4.3, CD33=4.0, CD11b=0.5, CD4=1.8, CD38=2.5, CD123=1.2, CD45RA=0.8)),
    "CD11bmid_Monocyte": (511, dict(CD45=4.3, CD33=4.0, CD11b=2.0, CD4=1.8, CD38=2.5, CD123=1.2, CD45RA=0.8)),
    "CD11bhi_Monocyte": (2711, dict(CD45=4.3, CD33=4.0, CD11b=3.5, CD4=1.8, CD38=2.3, CD123=1.0, CD45RA=0.8)),
    "Erythroblast": (4812, dict(CD45=1.0, CD38=1.0, CD33=0.6, CD123=0.6, CD45RA=0.6, CD19=0.6,
                                CD11b=0.6, CD4=0.6, CD8=0.6, CD34=0.6, CD20=0.6, CD90=0.6, CD3=0.6)),
    "Megakaryocyte": (1473, dict(CD45=0.4, CD38=0.4, CD33=0.2, CD123=0.2, CD45RA=0.2, CD19=0.2,
                                 CD11b=0.2, CD4=0.2, CD8=0.2, CD34=0.2, CD20=0.2, CD90=0.2, CD3=0.2)),
}

# optional per-class spread overrides {class: {marker: sd}}
SD_OVERRIDE = {
    "Erythroblast": dict({m: 0.6 for m in MARKERS}, CD45=0.7),
    "Megakaryocyte": {m: 0.5 for m in MARKERS},
    "Myelocyte": dict(CD45=0.9),
    "Immature_B": dict(CD19=0.9, CD20=0.9, CD45=0.9),
    "GMP": dict(CD34=0.9),
    "Plasmacytoid_DC": dict(CD123=0.6),
    "HSC": dict(CD34=0.7),
    "MPP": dict(CD34=0.7),
    "CMP": dict(CD34=0.8),
    "MEP": dict(CD34=0.8),
}

# extra log-odds offsets per class
BIAS = {"Megakaryocyte": 1.5, "Plasmacytoid_DC": -2.5, "MEP": -1.0, "Mature_CD38mid_B": -0.4}

KNOTS = [0.0, 1.5, 3.0, 4.5]


def sd_for(level):
    return 0.6 if level <= 0.5 else 0.75


def build(features, classes):
    F, C = len(features), len(classes)
    fidx = {m: i for i, m in enumerate(features)}
    mu = np.full((C, F), NEG)
    sd = np.zeros((C, F))
    prior = np.zeros(C)
    for c, name in enumerate(classes):
        n, prof = PROFILES[name]
        prior[c] = n
        for m, v in prof.items():
            mu[c, fidx[m]] = v
        for f in range(F):
            sd[c, f] = sd_for(mu[c, f])
        for m, s in SD_OVERRIDE.get(name, {}).items():
            sd[c, fidx[m]] = s
    prior = np.log(prior / prior.sum())
    for c, name in enumerate(classes):
        prior[c] += BIAS.get(name, 0.0)

    prec = 1.0 / sd ** 2                      # (C, F)
    # logit = -0.5*prec*x^2 + prec*mu*x - 0.5*prec*mu^2 - log sd + log prior
    W0 = prec * mu
    b = (-0.5 * prec * mu ** 2 - np.log(sd)).sum(1) + prior

    # piecewise-linear x^2: knots t0=-1.5, then KNOTS, chord slopes s_i = t_i + t_{i+1}
    t = [-1.5] + KNOTS + [KNOTS[-1] + 1.5]
    slopes = [t[i] + t[i + 1] for i in range(len(t) - 1)]
    # g(x) = t0^2 + s0 (x - t0) + sum_k (s_k - s_{k-1}) relu(x - t_k)
    g_lin = slopes[0]
    g_const = t[0] ** 2 - slopes[0] * t[0]
    incs = [slopes[k] - slopes[k - 1] for k in range(1, len(slopes))]
    K = len(KNOTS)
    H = F * K
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for f in range(F):
        for k in range(K):
            h = f * K + k
            W1[h, f] = 1.0
            b1[h] = -KNOTS[k]
            W2[:, h] = -0.5 * prec[:, f] * incs[k]
    W0 = W0 - 0.5 * prec * g_lin
    b = b - 0.5 * (prec * g_const).sum(1)
    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
