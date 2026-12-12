"""Hand-written diagonal-Gaussian (QDA-like) classifier for Levine_13dim bone-marrow populations.

Every class gets a hand-set prototype (expected asinh(v/5) level of each marker) and a per-marker
spread. The class log-likelihood under independent Gaussians is

    logit_k = sum_m [ -(x_m - mu_km)^2 / (2 s_km^2) - log s_km ] + alpha * log prior_k

which expands into a linear term in x_m and a term in x_m^2 whose coefficient depends on the class.
x_m^2 is shared by all classes, so it is computed once per marker by the hidden ReLU layer as a
piecewise-linear interpolant (4 hinges per marker -> 52 hidden units); the linear part of the
interpolant is folded into W0.
"""
import numpy as np

# Marker levels (asinh(v/5) scale): ~0 negative, ~1.5-2 dim, ~3-3.5 positive, ~4.5-5 bright.
# Defaults per class are "negative" (0.2) unless listed.
NEG = 0.2

PROTO = {
    #                CD45  CD45RA CD19 CD11b CD4  CD8  CD34 CD20 CD33 CD123 CD38 CD90 CD3
    'HSC':              dict(CD45=3.5, CD45RA=0.4, CD34=3.8, CD33=1.3, CD123=0.9, CD38=0.8, CD90=2.2),
    'MPP':              dict(CD45=3.5, CD45RA=0.8, CD34=3.8, CD33=1.5, CD123=1.0, CD38=0.9, CD90=0.4),
    'CMP':              dict(CD45=3.6, CD45RA=0.6, CD34=3.6, CD33=2.0, CD123=1.8, CD38=3.0, CD90=0.3),
    'GMP':              dict(CD45=3.8, CD45RA=2.5, CD34=3.4, CD33=2.4, CD123=2.0, CD38=3.2, CD90=0.3),
    'MEP':              dict(CD45=3.3, CD45RA=0.4, CD34=3.3, CD33=1.2, CD123=0.4, CD38=3.0, CD90=0.3),
    'Pre-B_I':          dict(CD45=3.2, CD45RA=1.5, CD19=2.8, CD34=3.4, CD20=0.3, CD38=4.0),
    'Pre-B_II':         dict(CD45=3.7, CD45RA=2.2, CD19=3.0, CD34=0.3, CD20=0.5, CD38=4.0),
    'Immature_B':       dict(CD45=4.2, CD45RA=3.2, CD19=3.0, CD20=2.6, CD38=3.5),
    'Mature_CD38mid_B': dict(CD45=4.6, CD45RA=3.6, CD19=3.0, CD20=3.8, CD38=2.4),
    'Mature_CD38lo_B':  dict(CD45=4.7, CD45RA=3.6, CD19=3.0, CD20=3.9, CD38=0.9),
    'Plasma_cell':      dict(CD45=3.0, CD45RA=0.8, CD19=1.5, CD20=0.3, CD33=0.5, CD38=5.0),
    'Naive_CD4+_T':     dict(CD45=5.0, CD45RA=3.5, CD4=3.3, CD38=1.8, CD3=3.5),
    'Mature_CD4+_T':    dict(CD45=5.0, CD45RA=1.0, CD4=3.3, CD38=1.0, CD3=3.5),
    'Naive_CD8+_T':     dict(CD45=5.0, CD45RA=3.5, CD8=4.0, CD38=1.8, CD3=3.5),
    'Mature_CD8+_T':    dict(CD45=5.0, CD45RA=2.0, CD8=4.0, CD38=1.0, CD3=3.5, CD11b=1.0),
    'NK':               dict(CD45=4.8, CD45RA=3.2, CD8=1.2, CD11b=1.8, CD38=2.6, CD3=0.3),
    'Plasmacytoid_DC':  dict(CD45=4.0, CD45RA=3.0, CD4=2.3, CD33=0.9, CD123=4.0, CD38=3.0),
    'Myelocyte':        dict(CD45=3.8, CD45RA=0.5, CD11b=2.8, CD33=2.5, CD123=0.7, CD38=2.0),
    'CD11b-_Monocyte':  dict(CD45=4.8, CD45RA=1.2, CD11b=0.5, CD4=2.0, CD33=4.0, CD123=1.5, CD38=2.3),
    'CD11bmid_Monocyte':dict(CD45=5.0, CD45RA=1.2, CD11b=2.5, CD4=2.0, CD33=4.0, CD123=1.5, CD38=2.0),
    'CD11bhi_Monocyte': dict(CD45=5.0, CD45RA=1.2, CD11b=4.0, CD4=2.0, CD33=4.0, CD123=1.5, CD38=2.0),
    'Erythroblast':     dict(CD45=0.8, CD38=1.0),
    'Megakaryocyte':    dict(CD45=2.0, CD45RA=0.8, CD11b=1.0, CD4=0.8, CD34=0.7, CD33=1.5, CD123=0.8,
                             CD38=1.5, CD90=0.5),
}

# Extra spread for populations whose phenotype in this panel is less certain / more heterogeneous.
SPREAD_SCALE = {
    'Megakaryocyte': 1.3,
    'Erythroblast': 1.2,
    'Myelocyte': 1.25,
    'Plasma_cell': 1.2,
    'NK': 1.1,
}
# Per-(class, marker) spread overrides (in asinh units).
SPREAD_OVERRIDE = {
    ('Mature_CD8+_T', 'CD45RA'): 1.0,   # memory/effector CD8 includes CD45RA+ TEMRA
    ('Mature_CD8+_T', 'CD11b'): 1.0,
    ('NK', 'CD8'): 1.1,                 # CD8 dim on a subset of NK
    ('NK', 'CD11b'): 1.0,
    ('Plasma_cell', 'CD19'): 1.0,
    ('HSC', 'CD90'): 0.8,
    ('Megakaryocyte', 'CD45'): 1.2,
}

COUNTS = {  # test-set counts per class, given in TASK.md (= 40% of each population)
    'HSC': 105, 'MPP': 61, 'CMP': 101, 'GMP': 29, 'MEP': 77, 'Pre-B_I': 96, 'Pre-B_II': 397,
    'Immature_B': 201, 'Mature_CD38mid_B': 243, 'Mature_CD38lo_B': 3119, 'Plasma_cell': 187,
    'Naive_CD4+_T': 2795, 'Mature_CD4+_T': 5585, 'Naive_CD8+_T': 3825, 'Mature_CD8+_T': 3129,
    'NK': 1545, 'Plasmacytoid_DC': 117, 'Myelocyte': 1210, 'CD11b-_Monocyte': 365,
    'CD11bmid_Monocyte': 511, 'CD11bhi_Monocyte': 2711, 'Erythroblast': 4812, 'Megakaryocyte': 1473,
}
PRIOR_WEIGHT = 0.5  # partial prior: macro-F1 rewards rare classes more than accuracy does

# Interpolation points for x^2 (piecewise linear); interior points become ReLU hinges.
KNOTS = np.array([-1.0, 0.75, 2.0, 3.25, 4.5, 6.5])


def default_sd(mu):
    return 0.45 + 0.08 * mu


def class_params(features, classes):
    M, K = len(features), len(classes)
    mu = np.full((K, M), NEG)
    sd = np.zeros((K, M))
    for k, c in enumerate(classes):
        p = PROTO[c]
        for m, f in enumerate(features):
            mu[k, m] = p.get(f, NEG)
            sd[k, m] = default_sd(mu[k, m]) * SPREAD_SCALE.get(c, 1.0)
            if (c, f) in SPREAD_OVERRIDE:
                sd[k, m] = SPREAD_OVERRIDE[(c, f)]
    return mu, sd


def build(features, classes):
    M, K = len(features), len(classes)
    mu, sd = class_params(features, classes)
    prec = 1.0 / sd ** 2

    # Quadratic-in-x coefficient a_km, linear coefficient c_km, constant
    a = -0.5 * prec                         # multiplies x_m^2
    c = mu * prec                           # multiplies x_m
    const = (-0.5 * mu ** 2 * prec - np.log(sd)).sum(1)
    counts = np.array([COUNTS[k] for k in classes], float)
    const += PRIOR_WEIGHT * np.log(counts / counts.sum())

    # Piecewise-linear x^2: f(x) = f(p0) + s0 (x - p0) + sum_j (s_j - s_{j-1}) relu(x - p_j)
    p = KNOTS
    f = p ** 2
    s = np.diff(f) / np.diff(p)             # slopes of segments
    hinges = p[1:-1]
    dslope = np.diff(s)
    J = len(hinges)
    H = M * J
    W1 = np.zeros((H, M))
    b1 = np.zeros(H)
    W2 = np.zeros((K, H))
    W0 = c.copy()
    b = const.copy()
    for m in range(M):
        # linear part of the interpolant
        W0[:, m] += a[:, m] * s[0]
        b += a[:, m] * (f[0] - s[0] * p[0])
        for j in range(J):
            h = m * J + j
            W1[h, m] = 1.0
            b1[h] = -hinges[j]
            W2[:, h] = a[:, m] * dslope[j]
    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
