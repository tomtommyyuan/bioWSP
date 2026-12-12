import numpy as np

# Hand-set Gaussian naive-Bayes classifier with class-specific variances.
# Each class gets a prototype (expected asinh(v/5) level of every marker) and a spread.
# log p(x|c) = sum_m [ -(x_m - mu)^2 / (2 s^2) - log s ]; the x_m^2 term is shared
# across classes up to the 1/s^2 factor, so it is computed by a piecewise-linear
# ReLU approximation of x^2 per marker in the hidden layer.

# Rough intensity scale (asinh(v/5)): negative ~0.3, dim ~1.5, mid ~2.5, pos ~3.5, hi ~4.5, very hi ~5.3
NEG = 0.3
SD_NEG = 0.6
SD_POS = 0.75

# class: {marker: mean or (mean, sd)}; unspecified markers -> NEG with SD_NEG
PROTO = {
    # CD34+ progenitors (CD34 and CD45 dimmer than first assumed)
    'HSC': {'CD45': (3.0, 0.9), 'CD34': (3.2, 1.0), 'CD38': (2.4, 0.9), 'CD90': (1.5, 0.8),
            'CD45RA': (0.3, 0.5), 'CD33': 1.0, 'CD123': 0.9},
    'MPP': {'CD45': (3.0, 0.9), 'CD34': (3.2, 1.0), 'CD38': (2.4, 0.9), 'CD90': (0.3, 0.5),
            'CD45RA': (0.3, 0.5), 'CD33': 1.0, 'CD123': 0.9},
    # dev confusion showed CMP and MEP swapped when CMP was given the higher CD123
    'CMP': {'CD45': (3.2, 0.9), 'CD34': (3.3, 1.0), 'CD38': (4.0, 0.8), 'CD45RA': (0.4, 0.5),
            'CD123': (0.3, 0.4), 'CD33': 1.2},
    'GMP': {'CD45': (3.7, 0.8), 'CD34': (3.0, 0.8), 'CD38': (3.6, 0.8), 'CD45RA': (2.3, 0.8),
            'CD123': (1.2, 0.6), 'CD33': (2.0, 0.8)},
    'MEP': {'CD45': (3.2, 0.9), 'CD34': (3.3, 1.0), 'CD38': (3.6, 0.8), 'CD45RA': (0.4, 0.5),
            'CD123': (1.1, 0.5), 'CD33': 1.2},
    # B lineage
    'Pre-B_I': {'CD45': 3.2, 'CD34': (3.2, 0.8), 'CD19': (3.0, 0.7), 'CD38': (4.5, 0.6),
                'CD20': (0.3, 0.5), 'CD45RA': 1.0},
    'Pre-B_II': {'CD45': 3.5, 'CD34': (0.3, 0.5), 'CD19': (3.0, 0.7), 'CD38': (5.2, 0.6),
                 'CD20': (0.5, 0.6), 'CD45RA': 0.8},
    'Immature_B': {'CD45': (2.8, 1.0), 'CD19': (1.8, 1.2), 'CD20': (1.2, 1.0), 'CD38': (2.8, 1.0),
                   'CD45RA': (1.3, 1.0)},
    'Mature_CD38mid_B': {'CD45': 4.5, 'CD19': (3.0, 0.7), 'CD20': (3.0, 0.9), 'CD38': (4.5, 0.6),
                         'CD45RA': (2.8, 0.9)},
    'Mature_CD38lo_B': {'CD45': 4.7, 'CD19': (3.0, 0.7), 'CD20': (3.5, 0.8), 'CD38': (2.9, 0.7),
                        'CD45RA': (3.2, 0.9)},
    'Plasma_cell': {'CD45': 3.0, 'CD38': (5.9, 0.45), 'CD19': (0.8, 0.7), 'CD20': (0.3, 0.5),
                    'CD45RA': 0.5, 'CD33': 0.6},
    # T / NK
    'Naive_CD4+_T': {'CD45': 5.3, 'CD3': (4.2, 0.7), 'CD4': (3.8, 0.7), 'CD45RA': (3.8, 0.7),
                     'CD38': 1.5},
    'Mature_CD4+_T': {'CD45': 5.3, 'CD3': (4.2, 0.7), 'CD4': (3.8, 0.7), 'CD45RA': (0.8, 0.7),
                      'CD38': 1.2},
    'Naive_CD8+_T': {'CD45': 5.3, 'CD3': (4.2, 0.7), 'CD8': (4.3, 0.7), 'CD45RA': (3.8, 0.7),
                     'CD38': 1.5},
    'Mature_CD8+_T': {'CD45': 5.3, 'CD3': (4.2, 0.7), 'CD8': (4.3, 0.7), 'CD45RA': (0.7, 0.7),
                      'CD38': 1.3, 'CD11b': (0.8, 0.9)},
    'NK': {'CD45': 5.0, 'CD3': (0.3, 0.5), 'CD45RA': (3.5, 0.8), 'CD8': (1.5, 1.2),
           'CD11b': (2.0, 1.1), 'CD38': (3.0, 0.8)},
    # myeloid
    'Plasmacytoid_DC': {'CD45': 4.5, 'CD123': (4.5, 0.5), 'CD45RA': (3.3, 0.6), 'CD4': (2.5, 0.5),
                        'CD38': (3.0, 0.6), 'CD33': 1.0},
    'Myelocyte': {'CD45': (1.8, 0.9), 'CD33': (0.9, 0.8), 'CD11b': (0.8, 0.9), 'CD38': (2.2, 0.9),
                  'CD45RA': 0.3, 'CD123': 0.4},
    'CD11b-_Monocyte': {'CD45': 4.8, 'CD33': (4.0, 0.7), 'CD4': (2.0, 0.7), 'CD38': (2.8, 0.7),
                        'CD11b': (0.3, 0.5), 'CD123': 1.5, 'CD45RA': 1.2},
    'CD11bmid_Monocyte': {'CD45': 5.0, 'CD33': (4.2, 0.7), 'CD4': (2.0, 0.7), 'CD38': (2.6, 0.7),
                          'CD11b': (1.65, 0.5), 'CD123': 1.5, 'CD45RA': 1.0},
    'CD11bhi_Monocyte': {'CD45': 5.0, 'CD33': (4.3, 0.7), 'CD4': (2.0, 0.7), 'CD38': (2.4, 0.7),
                         'CD11b': (3.1, 0.6), 'CD123': 1.4, 'CD45RA': 0.9},
    # CD45-negative cells: nearly indistinguishable on these 13 markers; erythroblasts a bit
    # more CD38+, megakaryocytes a bit more CD33+.
    'Erythroblast': {'CD45': (0.4, 0.6), 'CD38': (1.4, 0.8)},
    'Megakaryocyte': {'CD45': (0.4, 0.6), 'CD38': (0.9, 0.8), 'CD33': (0.7, 0.6)},
}

COUNTS = {'HSC': 105, 'MPP': 61, 'CMP': 101, 'GMP': 29, 'MEP': 77, 'Pre-B_I': 96, 'Pre-B_II': 397,
          'Immature_B': 201, 'Mature_CD38mid_B': 243, 'Mature_CD38lo_B': 3119, 'Plasma_cell': 187,
          'Naive_CD4+_T': 2795, 'Mature_CD4+_T': 5585, 'Naive_CD8+_T': 3825, 'Mature_CD8+_T': 3129,
          'NK': 1545, 'Plasmacytoid_DC': 117, 'Myelocyte': 1210, 'CD11b-_Monocyte': 365,
          'CD11bmid_Monocyte': 511, 'CD11bhi_Monocyte': 2711, 'Erythroblast': 4812,
          'Megakaryocyte': 1473}

PRIOR_WEIGHT = 0.3
BIAS = {'Immature_B': -1.5, 'GMP': -1.0, 'MPP': 0.5, 'MEP': -0.5}  # extra per-class logit offsets
SCALE = 1.0  # overall logit scale (irrelevant for argmax)

# Piecewise-linear approximation of x^2 on points P (linear extrapolation outside).
POINTS = [-0.8, 0.5, 1.75, 3.0, 4.25, 5.6]


def _sq_approx():
    p = np.array(POINTS)
    slopes = p[:-1] + p[1:]  # slope of chord of x^2 on each segment
    knots = p[1:-1]
    gammas = np.diff(slopes)
    # g(x) = alpha + beta*x + sum gamma_k relu(x - knot_k), with g(p0) = p0^2
    beta = slopes[0]
    alpha = p[0] ** 2 - beta * p[0]
    return alpha, beta, knots, gammas


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    D, C = len(features), len(classes)
    mu = np.full((C, D), NEG)
    sd = np.full((C, D), SD_NEG)
    for c, name in enumerate(classes):
        for m, v in PROTO[name].items():
            if isinstance(v, tuple):
                mu[c, idx[m]], sd[c, idx[m]] = v
            else:
                mu[c, idx[m]] = v
                sd[c, idx[m]] = SD_NEG if v < 1.0 else SD_POS
    prec = 1.0 / sd ** 2  # (C, D)

    alpha, beta, knots, gammas = _sq_approx()
    K = len(knots)
    # logit_c = sum_m [ -prec*g(x_m)/2 + prec*mu*x_m - prec*mu^2/2 - log sd ] + prior
    W0 = prec * mu - 0.5 * prec * beta
    b = (-0.5 * prec * alpha - 0.5 * prec * mu ** 2 - np.log(sd)).sum(1)
    tot = sum(COUNTS.values())
    b = b + PRIOR_WEIGHT * np.array([np.log(COUNTS[n] / tot) for n in classes])
    b = b + np.array([BIAS.get(n, 0.0) for n in classes])

    H = D * K
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for m in range(D):
        for k in range(K):
            h = m * K + k
            W1[h, m] = 1.0
            b1[h] = -knots[k]
            W2[:, h] = -0.5 * prec[:, m] * gammas[k]
    return {'W0': W0 * SCALE, 'b': b * SCALE, 'W1': W1, 'b1': b1, 'W2': W2 * SCALE}
