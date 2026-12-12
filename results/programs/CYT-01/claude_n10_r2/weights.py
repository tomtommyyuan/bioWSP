import numpy as np

# Classes (order of classes.txt):
# HSC, HSPC CD123-, HSPC CD123+, pro-B, pre-B, mature B, plasma, CD4 T, CD8 T, NK CD16-, NK CD16+, pDC, mono, baso
#
# The model works in a "positivity" space: each hidden pair of ReLUs computes a clipped ramp
#   p = clip((x - lo) / (hi - lo), 0, 1)
# of one marker, i.e. how clearly a cell is positive for that marker above a threshold (some markers have
# several ramps, to separate dim / bright / very bright).  Every class has a target positivity t in [0, 1]
# on every ramp (its gating phenotype), and the logit is a weighted nearest-prototype score
#   logit_c = sum_r w_r * (2 t_cr p_r - t_cr^2) + prior_c   (= -sum w (p - t)^2 up to a class-free term).

CLS = ['HSC', 'HSPCm', 'HSPCp', 'ProB', 'PreB', 'MatB', 'Plasma', 'CD4T', 'CD8T',
       'NKm', 'NKp', 'pDC', 'Mono', 'Baso']

#  name, marker, lo, hi, weight, targets for the 14 classes
#                                          HSC  H-   H+  ProB PreB MatB Plas CD4  CD8  NK-  NK+  pDC  Mono Baso
RAMPS = [
    ('CD45RA',  'CD45RA', 0.5, 2.0, 1.0, [0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.2, 0.6, 0.8, 1.0, 1.0, 1.0, 0.5, 0.5]),
    ('CD133',   'CD133',  0.5, 2.0, 1.5, [1.0, 0.7, 0.7, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD19',    'CD19',   0.3, 1.5, 3.0, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD22',    'CD22',   0.5, 2.0, 1.0, [0.0, 0.0, 0.0, 0.5, 0.7, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.4]),
    ('CD11b',   'CD11b',  0.3, 1.5, 1.5, [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.8, 0.0, 1.0, 1.0]),
    ('CD4',     'CD4',    0.5, 2.0, 2.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8, 0.7, 0.2]),
    ('CD8',     'CD8',    0.8, 2.2, 2.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.5, 0.0, 0.0, 0.0]),
    ('CD34',    'CD34',   0.5, 2.0, 3.0, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('Flt3',    'Flt3',   0.5, 2.0, 0.5, [0.3, 0.4, 0.6, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.3, 0.0]),
    ('CD20',    'CD20',   0.8, 2.3, 2.0, [0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD20hi',  'CD20',   2.0, 3.5, 1.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD123',   'CD123',  0.3, 1.5, 2.0, [0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0]),
    ('CD123hi', 'CD123',  2.0, 3.5, 2.0, [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
    ('CD14',    'CD14',   0.2, 1.0, 2.5, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    ('CD33',    'CD33',   0.3, 1.2, 2.5, [0.3, 0.3, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.8]),
    ('CD11c',   'CD11c',  0.3, 1.5, 1.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.1, 0.4, 0.6, 0.0, 1.0, 0.5]),
    ('CD7',     'CD7',    0.5, 2.0, 3.0, [0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.0, 0.0]),
    ('CD16',    'CD16',   0.4, 1.6, 2.5, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0]),
    ('CD38',    'CD38',   0.5, 2.0, 1.5, [0.45, 1.0, 1.0, 1.0, 1.0, 0.8, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ('CD38hi',  'CD38',   2.5, 4.0, 2.0, [0.0, 0.6, 0.6, 1.0, 1.0, 0.2, 1.0, 0.0, 0.1, 0.5, 0.5, 0.6, 0.4, 0.5]),
    ('CD38vhi', 'CD38',   4.0, 5.5, 2.0, [0.0, 0.0, 0.0, 0.5, 0.8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD13',    'CD13',   0.3, 1.5, 1.0, [0.4, 0.3, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.6]),
    ('CD3',     'CD3',    0.5, 2.0, 3.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD117',   'CD117',  0.5, 2.0, 1.0, [0.7, 0.8, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.1]),
    ('HLADR',   'HLA-DR', 0.5, 2.0, 2.0, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.1, 0.2, 0.1, 0.1, 1.0, 1.0, 0.0]),
    ('HLADRhi', 'HLA-DR', 2.0, 3.5, 1.0, [0.6, 0.7, 0.7, 0.7, 0.8, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.8, 0.0]),
    ('CD64',    'CD64',   0.3, 1.2, 1.5, [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 0.0]),
    ('CD45',    'CD45',   1.5, 3.0, 1.0, [0.5, 0.7, 0.7, 0.5, 0.7, 1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ('CD45hi',  'CD45',   3.5, 5.0, 1.5, [0.0, 0.1, 0.1, 0.0, 0.1, 0.7, 0.2, 1.0, 1.0, 1.0, 1.0, 0.5, 0.8, 0.3]),
    ('CD38xhi', 'CD38',   5.0, 6.5, 2.5, [0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ('CD44',    'CD44',   1.5, 3.5, 1.5, [0.8, 1.0, 1.0, 0.6, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ('CD19hi',  'CD19',   2.0, 3.5, 1.0, [0.0, 0.0, 0.0, 0.7, 0.8, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
]

# Rough relative abundances among gated bone-marrow populations (prior knowledge).
PRIOR = [0.008, 0.03, 0.004, 0.006, 0.06, 0.15, 0.0015, 0.25, 0.2, 0.04, 0.02, 0.01, 0.18, 0.01]
PRIOR_STRENGTH = 0.15

_ANTI_MYELOID_NK = {'CD33': -1.2, 'CD14': -0.8, 'CD64': -0.5}
_ANTI_MYELOID_T = {'CD33': -0.4, 'CD14': -0.4, 'CD64': -0.3}
LINEAR_PENALTY = {'NKm': _ANTI_MYELOID_NK, 'NKp': _ANTI_MYELOID_NK,
                  'CD4T': _ANTI_MYELOID_T, 'CD8T': _ANTI_MYELOID_T,
                  # basophils: HLA-DR-, CD14-, CD64-
                  'Baso': {'CD14': -0.5, 'HLA-DR': -0.2, 'CD64': -0.3},
                  # pDCs: CD11b-, CD13-
                  'pDC': {'CD11b': -0.3, 'CD13': -0.3},
                  # plasma cells: no myeloid markers
                  'Plasma': {'CD33': -0.5, 'CD14': -0.5, 'CD11b': -0.3, 'CD64': -0.3}}

# Monocytes are heterogeneous (classical / intermediate / non-classical): soften their targets on the
# markers that vary within the population (CD33 stays a firm requirement).
MONO_SOFT = {'CD14': 0.8, 'HLADR': 0.8, 'HLADRhi': 0.5, 'CD64': 0.7, 'CD11b': 0.8, 'CD11c': 0.8, 'CD13': 0.8}


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    nf, nc = len(features), len(classes)
    H = 2 * len(RAMPS)
    W1 = np.zeros((H, nf)); b1 = np.zeros(H); W2 = np.zeros((nc, H))
    W0 = np.zeros((nc, nf)); b = np.zeros(nc)
    for r, (name, m, lo, hi, w, t) in enumerate(RAMPS):
        t = np.asarray(t, dtype=float).copy()
        if name in MONO_SOFT:
            t[CLS.index('Mono')] = MONO_SOFT[name]
        j = idx[m]
        s = 1.0 / (hi - lo)
        # p = s*relu(x-lo) - s*relu(x-hi)
        W1[2 * r, j] = 1.0; b1[2 * r] = -lo
        W1[2 * r + 1, j] = 1.0; b1[2 * r + 1] = -hi
        coef = 2.0 * w * t
        W2[:, 2 * r] += coef * s
        W2[:, 2 * r + 1] -= coef * s
        b -= w * t ** 2
    # Direct linear evidence against lymphoid classes from myeloid-only markers (monocytes can carry dim,
    # Fc-mediated signal on lymphoid markers, so their unambiguous myeloid markers get extra say).
    for c, k in LINEAR_PENALTY.items():
        for m, v in k.items():
            W0[CLS.index(c), idx[m]] += v
    b += PRIOR_STRENGTH * np.log(np.array(PRIOR))
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
