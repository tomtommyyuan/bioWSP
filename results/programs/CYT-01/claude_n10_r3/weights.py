import numpy as np

# Nearest-centroid classifier in a "positivity" space, plus one extra unit for very bright CD38.
#
# Each marker m is mapped to p_m = (min(x_m, hi_m) - lo_m) / (hi_m - lo_m): about 0 for a
# negative cell, 1 for a clearly positive one; brightness above hi_m is not used, so a cell
# that is brighter than expected is not penalised.  min(x, hi) = x - relu(x - hi), which is
# one hidden ReLU unit per marker (W1 = I, b1 = -hi).
#
# Each class has a hand-written prototype mu[c, m] in that space (0 neg, ~0.5 dim, 1 pos), and
# each marker a shared precision a[m].  With shared precisions the Gaussian log-likelihood
#   -0.5 sum_m a_m (p_m - mu_cm)^2 = sum_m a_m mu_cm p_m - 0.5 sum_m a_m mu_cm^2 + const(x)
# is linear in p, hence the model is exactly  W0 x + b + W2 relu(W1 x + b1).
#
# Plasma cells are the brightest CD38 cells of the marrow; an extra hidden unit
# relu(CD38 - PLASMA_CD38) adds evidence for them, and a negative bias keeps them from being a
# catch-all for cells that are dim on everything.

MARKERS = ['CD45RA', 'CD133', 'CD19', 'CD22', 'CD11b', 'CD4', 'CD8', 'CD34', 'Flt3', 'CD20',
           'CXCR4', 'CD235ab', 'CD45', 'CD123', 'CD321', 'CD14', 'CD33', 'CD47', 'CD11c', 'CD7',
           'CD15', 'CD16', 'CD44', 'CD38', 'CD13', 'CD3', 'CD61', 'CD117', 'CD49d', 'HLA-DR',
           'CD64', 'CD41']

# (lo, hi) of the asinh(v/5) range mapped onto [0, 1]
RANGE = {m: (0.5, 2.3) for m in MARKERS}
RANGE.update({
    'CD45': (3.0, 5.5),
    'CD38': (1.0, 4.5),
    'CD44': (2.0, 5.0),
    'CD45RA': (0.5, 3.0),
    'CD8': (0.8, 2.8),
    'CD123': (0.5, 3.0),
    'CD16': (0.4, 2.0),
    'CD47': (2.0, 4.5),
    'CD49d': (1.0, 3.5),
})

PLASMA_CD38 = 5.3     # asinh level above which CD38 is "plasma-bright"
PLASMA_GAIN = 3.0      # logit per asinh unit above it
PLASMA_BIAS = -1.5

# Defaults (for markers not listed in a class profile)
DEFAULT = {m: 0.0 for m in MARKERS}
DEFAULT.update({'CD44': 0.8, 'CD47': 0.8, 'CD49d': 0.8, 'CXCR4': 0.5, 'CD321': 0.3})

HLA = 'HLA-DR'
PROFILES = {
    'CD34+CD38lo_HSCs': {'CD34': 1.0, 'CD38': 0.0, 'CD133': 0.7, 'CD117': 0.6, HLA: 0.8,
                         'CD33': 0.4, 'CD13': 0.4, 'Flt3': 0.3, 'CD123': 0.1, 'CD45': 0.3,
                         'CD45RA': 0.1, 'CD44': 0.6},
    'CD34+CD38+CD123-_HSPCs': {'CD34': 1.0, 'CD38': 0.4, 'CD133': 0.5, 'CD117': 0.7, HLA: 0.9,
                               'CD33': 0.5, 'CD13': 0.5, 'Flt3': 0.3, 'CD123': 0.1, 'CD45': 0.3,
                               'CD45RA': 0.2, 'CD44': 0.6},
    'CD34+CD38+CD123+_HSPCs': {'CD34': 1.0, 'CD38': 0.5, 'CD133': 0.5, 'CD117': 0.5, HLA: 0.9,
                               'CD33': 0.6, 'CD13': 0.4, 'Flt3': 0.6, 'CD123': 0.8, 'CD45': 0.4,
                               'CD45RA': 0.6, 'CD44': 0.7},
    'Pro_B_cells': {'CD34': 0.9, 'CD19': 1.0, 'CD22': 0.4, HLA: 0.9, 'CD20': 0.0, 'CXCR4': 0.7,
                    'CD133': 0.2, 'CD38': 0.85, 'CD45': 0.2, 'CD45RA': 0.4, 'CD44': 0.4},
    'Pre_B_cells': {'CD19': 1.0, 'CD22': 0.6, HLA: 0.9, 'CD20': 0.1, 'CXCR4': 0.8, 'CD38': 0.9,
                    'CD45': 0.4, 'CD45RA': 0.6, 'CD44': 0.3},
    'Mature_B_cells': {'CD19': 1.0, 'CD20': 1.0, 'CD22': 0.9, HLA: 1.0, 'CXCR4': 0.7,
                       'CD38': 0.1, 'CD45': 0.9, 'CD45RA': 1.0, 'CD44': 0.9},
    'Plasma_B_cells': {'CD19': 0.3, HLA: 0.3, 'CD20': 0.0, 'CD22': 0.0, 'CXCR4': 0.7,
                       'CD38': 1.0, 'CD45': 0.3, 'CD45RA': 0.1, 'CD44': 0.9, 'CD49d': 1.0},
    'CD4_T_cells': {'CD3': 1.0, 'CD4': 1.0, 'CD7': 0.9, 'CD8': 0.0, 'CD38': 0.15, 'CD45': 1.0,
                    'CD45RA': 0.5, 'CD44': 1.0},
    'CD8_T_cells': {'CD3': 1.0, 'CD8': 1.0, 'CD7': 0.9, 'CD4': 0.0, 'CD38': 0.2, 'CD45': 1.0,
                    'CD45RA': 0.8, 'CD44': 1.0},
    'CD16-_NK_cells': {'CD7': 1.0, 'CD16': 0.0, 'CD11b': 0.3, 'CD8': 0.2, 'CD11c': 0.3,
                       'CD117': 0.2, 'CD38': 0.6, 'CD45': 1.0, 'CD45RA': 1.0, 'CD44': 1.0},
    'CD16+_NK_cells': {'CD7': 0.8, 'CD16': 1.0, 'CD11b': 0.6, 'CD8': 0.4, 'CD11c': 0.5,
                       'CD38': 0.6, 'CD45': 1.0, 'CD45RA': 1.0, 'CD44': 1.0},
    'pDCs': {'CD123': 1.0, HLA: 1.0, 'CD4': 0.7, 'CD33': 0.3, 'Flt3': 0.5, 'CD7': 0.2,
             'CD38': 0.6, 'CD45': 0.6, 'CD45RA': 0.9, 'CD44': 1.0},
    'Monocytes': {'CD14': 0.8, 'CD33': 0.9, 'CD11b': 0.6, 'CD11c': 0.8, 'CD13': 0.6,
                  'CD64': 0.5, HLA: 0.7, 'CD4': 0.4, 'CD15': 0.2, 'CD16': 0.1, 'CD123': 0.4,
                  'CD38': 0.5, 'CD45': 0.8, 'CD45RA': 0.2, 'CD44': 1.0},
    'Basophils': {'CD123': 1.0, HLA: 0.0, 'CD33': 0.6, 'CD11b': 0.4, 'CD13': 0.4, 'CXCR4': 0.7,
                  'CD11c': 0.2, 'CD49d': 1.0, 'CD44': 1.0, 'CD38': 0.6, 'CD45': 0.5,
                  'CD45RA': 0.2},
}

# Extra class biases: a mild prior (monocytes are common in marrow)
BIAS = {'Monocytes': 0.5, 'Basophils': -0.25}

# Shared per-marker precision (importance)
PREC = {m: 1.0 for m in MARKERS}
PREC.update({
    'CD19': 1.5, 'CD3': 1.5, 'CD34': 1.5, 'CD123': 1.2, 'CD14': 1.2, 'CD20': 1.5, 'CD16': 1.5,
    'CD7': 1.5, HLA: 1.2,
    'CD45': 0.8, 'CD38': 1.5, 'CD45RA': 0.4, 'CD22': 0.7, 'CD133': 0.5, 'CD117': 0.5,
    'Flt3': 0.4, 'CD13': 0.6, 'CD64': 0.6, 'CD15': 0.4, 'CXCR4': 0.3, 'CD44': 0.4,
    'CD49d': 0.3, 'CD11b': 0.8, 'CD11c': 0.8,
    'CD47': 0.0, 'CD321': 0.0, 'CD235ab': 0.0, 'CD61': 0.0, 'CD41': 0.0,
})


def build(features, classes):
    F, C = len(features), len(classes)
    mu = np.zeros((C, F))
    for ci, c in enumerate(classes):
        prof = dict(DEFAULT)
        prof.update(PROFILES[c])
        for mi, m in enumerate(features):
            mu[ci, mi] = prof[m]
    a = np.array([PREC[m] for m in features])
    lo = np.array([RANGE[m][0] for m in features])
    hi = np.array([RANGE[m][1] for m in features])
    r = hi - lo
    # p = (x - relu(x - hi) - lo) / r
    coef = a[None, :] * mu / r[None, :]          # weight on p_m, rescaled to x
    W0 = coef.copy()
    b = (-coef * lo[None, :]).sum(1) - 0.5 * (a[None, :] * mu ** 2).sum(1)

    H = F + 1
    W1 = np.zeros((H, F))
    W1[:F, :F] = np.eye(F)
    b1 = np.zeros(H)
    b1[:F] = -hi
    W2 = np.zeros((C, H))
    W2[:, :F] = -coef

    ci = {c: i for i, c in enumerate(classes)}
    fi = {m: i for i, m in enumerate(features)}
    pc = ci['Plasma_B_cells']
    W1[F, fi['CD38']] = 1.0
    b1[F] = -PLASMA_CD38
    W2[pc, F] = PLASMA_GAIN
    b[pc] += PLASMA_BIAS
    for c, v in BIAS.items():
        b[ci[c]] += v
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
