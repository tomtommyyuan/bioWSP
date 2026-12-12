import numpy as np

# Hand-set nearest-centroid (shared diagonal variance) classifier on upper-clipped asinh marker levels.
#   s_m = min(x_m, hi_m) = x_m - relu(x_m - hi_m)
#   logit_c = sum_m mu_cm * s_m / sig_m^2 - sum_m mu_cm^2 / (2 sig_m^2) + log prior_c
# All centroid levels (asinh(v/5) units) are written from knowledge of marker expression.

# Background (negative / unspecified) level per marker
BG = {
    'CD45RA': 1.0, 'CD133': 0.2, 'CD19': 0.1, 'CD22': 0.3, 'CD11b': 0.3, 'CD4': 0.2, 'CD8': 0.1,
    'CD34': 0.1, 'Flt3': 0.5, 'CD20': 0.1, 'CXCR4': 2.0, 'CD45': 4.0, 'CD123': 0.3, 'CD14': 0.2,
    'CD33': 0.3, 'CD11c': 0.3, 'CD7': 0.2, 'CD15': 0.2, 'CD16': 0.2, 'CD44': 4.0, 'CD38': 2.0,
    'CD13': 0.3, 'CD3': 0.1, 'CD117': 0.2, 'CD49d': 3.0, 'HLA-DR': 0.5, 'CD64': 0.3,
}

# Per-marker spread (smaller = more trusted / more decisive). Markers not listed get weight 0.
SIG = {
    'CD45RA': 1.1, 'CD133': 0.9, 'CD19': 0.7, 'CD22': 1.1, 'CD11b': 0.9, 'CD4': 0.7, 'CD8': 0.7,
    'CD34': 0.7, 'Flt3': 1.3, 'CD20': 0.8, 'CXCR4': 1.5, 'CD45': 1.0, 'CD123': 0.7, 'CD14': 0.8,
    'CD33': 0.8, 'CD11c': 0.9, 'CD7': 0.8, 'CD15': 1.3, 'CD16': 0.8, 'CD44': 1.5, 'CD38': 0.8,
    'CD13': 1.0, 'CD3': 0.7, 'CD117': 1.0, 'CD49d': 1.5, 'HLA-DR': 0.8, 'CD64': 1.0,
}

PROFILES = {
    'CD34+CD38lo_HSCs': dict(
        CD45RA=0.5, CD133=3.0, CD22=0.3, CD34=4.0, Flt3=1.5, CXCR4=1.5, CD45=3.5, CD123=1.0,
        CD33=1.5, CD7=0.5, CD44=4.0, CD38=1.2, CD13=1.5, CD117=2.5, CD49d=3.0, **{'HLA-DR': 3.5}),
    'CD34+CD38+CD123-_HSPCs': dict(
        CD45RA=1.0, CD133=2.0, CD34=4.0, Flt3=1.2, CXCR4=1.5, CD45=3.5, CD123=0.6, CD33=2.0,
        CD7=0.5, CD44=4.0, CD38=3.5, CD13=2.0, CD117=3.0, CD49d=3.0, CD64=0.5, **{'HLA-DR': 3.5}),
    'CD34+CD38+CD123+_HSPCs': dict(
        CD45RA=2.5, CD133=2.0, CD34=4.0, Flt3=2.0, CXCR4=1.5, CD45=3.8, CD123=2.5, CD33=2.5,
        CD44=4.0, CD38=3.5, CD13=2.5, CD117=2.5, CD49d=3.0, CD64=1.0, **{'HLA-DR': 4.0}),
    'Pro_B_cells': dict(
        CD45RA=1.5, CD133=0.5, CD19=3.0, CD22=1.5, CD34=3.5, Flt3=1.0, CD20=0.2, CXCR4=3.0,
        CD45=3.0, CD123=0.5, CD44=3.0, CD38=4.5, CD49d=3.0, **{'HLA-DR': 4.0}),
    'Pre_B_cells': dict(
        CD45RA=1.5, CD19=3.0, CD22=2.0, CD34=0.3, CD20=1.0, CXCR4=3.0, CD45=3.8, CD44=2.5,
        CD38=4.5, CD49d=3.0, **{'HLA-DR': 4.0}),
    'Mature_B_cells': dict(
        CD45RA=3.5, CD19=3.5, CD22=3.0, CD20=4.5, CXCR4=2.5, CD45=4.8, CD44=3.5, CD38=2.0,
        CD49d=2.5, CD11c=0.5, **{'HLA-DR': 4.5}),
    'Plasma_B_cells': dict(
        CD45RA=0.5, CD19=1.5, CD22=0.5, CD20=0.3, CXCR4=3.0, CD45=3.0, CD44=4.5, CD38=5.5,
        CD49d=3.5, **{'HLA-DR': 2.0}),
    'CD4_T_cells': dict(
        CD45RA=2.0, CD4=3.5, CD8=0.2, CD45=5.0, CD3=4.5, CD7=3.0, CD44=4.0, CD38=1.5, CD49d=2.0,
        CXCR4=2.0, CD11b=0.2, CD16=0.1, CD33=0.2, CD11c=0.2, CD123=0.2),
    'CD8_T_cells': dict(
        CD45RA=3.0, CD4=0.3, CD8=4.5, CD45=5.0, CD3=4.5, CD7=3.2, CD44=4.0, CD38=1.5, CD49d=2.5,
        CXCR4=2.0, CD11b=0.8, CD16=0.4, CD11c=0.5, **{'HLA-DR': 0.8}),
    'CD16-_NK_cells': dict(
        CD45RA=3.0, CD4=0.2, CD8=1.2, CD45=4.8, CD3=0.2, CD7=3.5, CD44=4.5, CD38=3.0, CD49d=2.5,
        CXCR4=1.5, CD11b=1.2, CD16=0.4, CD11c=1.0, CD117=0.8, CD33=0.5, CD123=0.4,
        **{'HLA-DR': 0.8}),
    'CD16+_NK_cells': dict(
        CD45RA=3.5, CD8=1.2, CD45=4.8, CD3=0.2, CD7=3.2, CD44=4.5, CD38=3.0, CD49d=2.5,
        CXCR4=1.5, CD11b=2.0, CD16=3.5, CD11c=2.0, **{'HLA-DR': 0.5}),
    'pDCs': dict(
        CD45RA=3.0, CD4=2.5, CD45=4.0, CD123=4.5, CD33=1.0, CD11c=0.3, CD38=2.5, CD44=4.0,
        CD49d=3.0, CXCR4=3.0, Flt3=1.5, CD7=1.0, CD22=0.8, CD34=0.2, CD14=0.2, CD11b=0.2,
        CD13=0.3, CD64=0.3, CD16=0.0, **{'HLA-DR': 4.5}),
    'Monocytes': dict(
        CD45RA=1.0, CD4=2.0, CD45=4.5, CD123=1.5, CD33=4.0, CD11c=4.0, CD11b=3.5, CD14=4.0,
        CD13=3.5, CD64=3.5, CD15=0.8, CD16=0.5, CD38=2.5, CD44=4.8, CD49d=3.0, CXCR4=1.5,
        Flt3=1.0, **{'HLA-DR': 4.0}),
    'Basophils': dict(
        CD45RA=0.5, CD4=0.5, CD45=3.8, CD123=4.0, CD33=2.5, CD11c=1.5, CD11b=1.5, CD14=0.3,
        CD13=2.0, CD64=0.5, CD15=0.3, CD38=3.0, CD44=4.5, CD49d=3.5, CXCR4=3.0, CD22=1.0,
        Flt3=0.3, **{'HLA-DR': 0.3}),
}

COUNTS = {
    'CD34+CD38lo_HSCs': 250, 'CD34+CD38+CD123-_HSPCs': 1229, 'CD34+CD38+CD123+_HSPCs': 122,
    'Pro_B_cells': 310, 'Pre_B_cells': 2783, 'Mature_B_cells': 4200, 'Plasma_B_cells': 87,
    'CD4_T_cells': 8235, 'CD8_T_cells': 6903, 'CD16-_NK_cells': 1303, 'CD16+_NK_cells': 470,
    'pDCs': 580, 'Monocytes': 4988, 'Basophils': 261,
}

HSC, HM, HP = 'CD34+CD38lo_HSCs', 'CD34+CD38+CD123-_HSPCs', 'CD34+CD38+CD123+_HSPCs'
PRO, PRE, MAT, PC = 'Pro_B_cells', 'Pre_B_cells', 'Mature_B_cells', 'Plasma_B_cells'
T4, T8, NKN, NKP = 'CD4_T_cells', 'CD8_T_cells', 'CD16-_NK_cells', 'CD16+_NK_cells'
PDC, MONO, BASO = 'pDCs', 'Monocytes', 'Basophils'

# Gating markers: (marker, ramp start, ramp end, {class: +0.5 positive / -0.5 negative}); '*' = all others.
GATES = [
    ('CD3', 1.2, 2.4, {T4: 1., T8: 1., '*': -1.}),
    ('CD19', 1.0, 2.0, {PRO: .5, PRE: .5, MAT: .5, PC: 0., '*': -.5}),
    ('CD34', 1.5, 2.5, {HSC: .5, HM: .5, HP: .5, PRO: .5, '*': -.5}),
    ('CD38', 1.8, 2.8, {HSC: -.5, HM: .5, HP: .5}),
    ('CD123', 1.5, 2.3, {HM: -.5, HP: .5, PDC: .5, BASO: .5}),
    ('CD16', 1.5, 2.5, {NKN: -.5, NKP: .5}),
    ('CD4', 1.5, 2.5, {T4: .5, T8: -.5}),
    ('CD8', 1.8, 2.8, {T4: -.5, T8: .5}),
    ('CD20', 2.0, 3.0, {PRO: -.5, PRE: -.5, MAT: .5, PC: -.5}),
    ('HLA-DR', 1.5, 2.5, {BASO: -1., PDC: 1., MONO: .5}),
    ('CD14', 1.5, 2.5, {MONO: .5, PDC: -.5, BASO: -.5, '*': -.25}),
    ('CD7', 1.3, 2.3, {NKN: .5, NKP: .5, PRO: -.5, PRE: -.5, MAT: -.5, PC: -.5, MONO: -.5,
                       BASO: -.5, PDC: -.25}),
]
GATE_STRENGTH = 4.0

# Prior strength: <1 tempers the class-frequency prior (macro-F1 rewards small classes).
PRIOR_SCALE = 0.5


def centroids(features, classes):
    D, C = len(features), len(classes)
    mu = np.zeros((C, D))
    for ci, c in enumerate(classes):
        prof = PROFILES[c]
        for mi, m in enumerate(features):
            mu[ci, mi] = prof.get(m, BG.get(m, 0.0))
    w = np.array([1.0 / SIG[m] ** 2 if m in SIG else 0.0 for m in features])
    return mu, w


def build(features, classes):
    D, C = len(features), len(classes)
    mu, w = centroids(features, classes)
    A = mu * w[None, :]                                   # (C, D)
    hi = mu.max(axis=0) + 0.5                             # upper clip per marker
    prior = np.log(np.array([COUNTS[c] for c in classes], float))
    prior -= prior.mean()
    b = -0.5 * (mu ** 2 * w[None, :]).sum(axis=1) + PRIOR_SCALE * prior

    W1 = [np.eye(D)]
    b1 = [-hi]
    W2 = [-A]

    # Soft gates: g = clip((x - lo)/(hi - lo), 0, 1) = (relu(x-lo) - relu(x-hi))/(hi-lo)
    cidx = {c: i for i, c in enumerate(classes)}
    fidx = {m: i for i, m in enumerate(features)}
    for m, lo, up, sign in GATES:
        votes = np.zeros(C)
        for c, s in sign.items():
            if c == '*':
                continue
            votes[cidx[c]] = s
        if '*' in sign:
            for c in classes:
                if c not in sign:
                    votes[cidx[c]] = sign['*']
        r1 = np.zeros((2, D))
        r1[:, fidx[m]] = 1.0
        W1.append(r1)
        b1.append(np.array([-lo, -up]))
        col = GATE_STRENGTH * votes / (up - lo)
        W2.append(np.stack([col, -col], axis=1))
    W1 = np.concatenate(W1, 0)
    b1 = np.concatenate(b1)
    W2 = np.concatenate(W2, 1)
    return {
        'W0': A.astype(np.float64), 'b': b.astype(np.float64),
        'W1': W1.astype(np.float64), 'b1': b1.astype(np.float64), 'W2': W2.astype(np.float64),
    }
