"""Hand-written gating-style classifier for Levine_32dim bone-marrow populations.

Each hidden-unit pair turns one marker into a saturated positivity score
    s = clip((x - lo) / (hi - lo), 0, 1) = (relu(x - lo) - relu(x - hi)) / (hi - lo)
(0 = negative, 1 = positive).  Each class has a target positivity t in [0, 1] per score
(0 = negative, 1 = positive, 0.5 = don't care) and a weight w.  The class logit is a
nearest-centroid score in positivity space,
    logit_c = -sum_m w_cm (s_m - t_cm)^2  ~=  sum_m w_cm ((2 t_cm - 1) s_m - t_cm^2),
using s^2 ~= s for saturated scores, which makes it linear in the hidden units.
"""
import numpy as np

# score name -> (marker, lo, hi, weight)
SCORES = [
    ('CD45RA', 'CD45RA', 1.0, 3.0, 1.0),
    ('CD133', 'CD133', 1.0, 2.5, 1.5),
    ('CD19', 'CD19', 0.6, 2.0, 4.0),
    ('CD22', 'CD22', 1.0, 2.5, 1.5),
    ('CD11b', 'CD11b', 0.5, 1.8, 1.5),
    ('CD4', 'CD4', 1.0, 2.5, 2.5),
    ('CD8', 'CD8', 0.8, 2.5, 2.5),
    ('CD34', 'CD34', 0.7, 2.0, 4.0),
    ('Flt3', 'Flt3', 0.5, 2.0, 0.5),
    ('CD20', 'CD20', 0.5, 1.8, 3.0),
    ('CXCR4', 'CXCR4', 1.0, 3.0, 0.5),
    ('CD45', 'CD45', 2.5, 4.5, 1.5),
    ('CD123', 'CD123', 1.0, 2.5, 3.0),
    ('CD123hi', 'CD123', 2.5, 4.0, 2.0),
    ('CD14', 'CD14', 0.4, 1.6, 3.0),
    ('CD33', 'CD33', 0.5, 1.8, 2.0),
    ('CD11c', 'CD11c', 0.5, 1.8, 1.5),
    ('CD7', 'CD7', 1.0, 2.5, 3.0),
    ('CD15', 'CD15', 1.0, 2.5, 0.5),
    ('CD16', 'CD16', 0.5, 1.8, 3.0),
    ('CD38', 'CD38', 1.0, 3.0, 2.0),
    ('CD38hi', 'CD38', 4.0, 5.5, 2.5),
    ('CD38vhi', 'CD38', 4.8, 6.0, 3.0),
    ('CD13', 'CD13', 0.5, 1.8, 1.5),
    ('CD3', 'CD3', 1.0, 2.5, 4.0),
    ('CD117', 'CD117', 0.8, 2.0, 1.5),
    ('HLA-DR', 'HLA-DR', 1.0, 3.0, 3.0),
    ('CD64', 'CD64', 0.4, 1.6, 1.5),
    # composite myeloid score: mean of the classical monocyte markers
    ('MYE', ('CD33', 'CD14', 'CD11b', 'CD64', 'CD13', 'CD11c'), 0.3, 1.3, 4.0),
]

CLASSES = ['CD34+CD38lo_HSCs', 'CD34+CD38+CD123-_HSPCs', 'CD34+CD38+CD123+_HSPCs',
           'Pro_B_cells', 'Pre_B_cells', 'Mature_B_cells', 'Plasma_B_cells', 'CD4_T_cells',
           'CD8_T_cells', 'CD16-_NK_cells', 'CD16+_NK_cells', 'pDCs', 'Monocytes', 'Basophils']

# target positivity per score, columns in CLASSES order:
#            HSC  H123- H123+ ProB PreB MatB Plas  CD4T CD8T NK16- NK16+ pDC  Mono Baso
TARGETS = {
    'CD45RA':  [0.2, 0.3, 0.6, 0.5, 0.5, 1.0, 0.2, 0.5, 0.75, 0.75, 1.0, 1.0, 0.3, 0.3],
    'CD133':   [1.0, 0.6, 0.6, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CD19':    [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CD22':    [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.3],
    'CD11b':   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.4, 0.75, 0.0, 1.0, 0.75],
    'CD4':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.75, 0.6, 0.2],
    'CD8':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.4, 0.0, 0.0, 0.0],
    'CD34':    [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'Flt3':    [0.5, 0.6, 0.75, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.5, 0.2],
    'CD20':    [0.0, 0.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CXCR4':   [0.5, 0.5, 0.5, 0.75, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75],
    'CD45':    [0.3, 0.3, 0.3, 0.2, 0.4, 0.9, 0.4, 1.0, 1.0, 0.9, 0.9, 0.6, 0.7, 0.5],
    'CD123':   [0.2, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0],
    'CD123hi': [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
    'CD14':    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0],
    'CD33':    [0.3, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.6],
    'CD11c':   [0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, 0.5, 0.0, 1.0, 0.4],
    'CD7':     [0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.0, 0.0],
    'CD15':    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0],
    'CD16':    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0],
    'CD38':    [0.25, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.3, 0.3, 0.8, 0.8, 0.8, 0.8, 0.9],
    'CD38hi':  [0.0, 0.2, 0.2, 0.4, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CD13':    [0.4, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.6],
    'CD3':     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CD117':   [0.8, 0.8, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
    'HLA-DR':  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.1, 0.2, 0.15, 0.15, 1.0, 1.0, 0.0],
    'CD64':    [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    'MYE':     [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.1, 1.0, 0.4],
}
# plasma cells: CD19 dim/neg, HLA-DR low, CD45 dim
TARGETS['CD19'][6] = 0.3
TARGETS['HLA-DR'][6] = 0.3
TARGETS['CD45'][6] = 0.3
# extremely bright CD38 is specific to plasma cells
TARGETS['CD38vhi'] = [0.0] * 14
TARGETS['CD38vhi'][6] = 1.0
# B-cell precursors (hematogones) are CD38 bright, mature B cells CD38 low/intermediate
TARGETS['CD38hi'][3] = 0.6
TARGETS['CD38hi'][4] = 0.6
TARGETS['CD38hi'][5] = 0.1
TARGETS['CD20'][4] = 0.15
TARGETS['CD38'][5] = 0.4
TARGETS['CD38'][0] = 0.1   # HSCs: CD38 low

# optional per-class multipliers on a score's weight: (score, class) -> factor
CLASS_WEIGHT = {
    ('CD7', 'CD16-_NK_cells'): 2.0,   # NK cells gated as CD3- CD7+
    ('CD7', 'CD16+_NK_cells'): 2.0,
    ('CD14', 'Basophils'): 2.0,       # basophils are CD14- CD64-
    ('CD64', 'Basophils'): 2.0,
    ('CD123hi', 'Basophils'): 2.0,    # basophils are CD123 very bright
    ('CD45', 'Pre_B_cells'): 2.0,     # precursors CD45 dim, mature B CD45 bright
    ('CD45', 'Mature_B_cells'): 2.0,
    ('CD22', 'Pre_B_cells'): 1.5,
    ('CD22', 'Mature_B_cells'): 1.5,
    ('CD38hi', 'Pre_B_cells'): 2.0,   # CD38 brightness separates precursors from mature B
    ('CD38hi', 'Mature_B_cells'): 2.0,
    ('CD38', 'Pre_B_cells'): 1.5,
    ('CD38', 'Mature_B_cells'): 1.5,
    ('CD19', 'CD34+CD38+CD123-_HSPCs'): 1.5,  # CD34+ CD19(dim)+ cells are pro-B
    ('CD19', 'CD34+CD38lo_HSCs'): 1.5,
    ('MYE', 'CD16-_NK_cells'): 1.5,   # NK cells lack myeloid markers and HLA-DR
    ('CD33', 'CD16-_NK_cells'): 1.5,
    ('CD14', 'CD16-_NK_cells'): 1.5,
    ('HLA-DR', 'CD16-_NK_cells'): 1.5,
}

BIAS = {'Plasma_B_cells': -3.0}  # extra per-class bias (plasma cells are rare)


def build(features, classes):
    fidx = {m: i for i, m in enumerate(features)}
    cidx = {c: i for i, c in enumerate(CLASSES)}
    F, C, S = len(features), len(classes), len(SCORES)
    H = 2 * S
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for k, (name, marker, lo, hi, w) in enumerate(SCORES):
        markers = (marker,) if isinstance(marker, str) else marker
        for mk in markers:
            W1[2 * k, fidx[mk]] = 1.0 / len(markers)
            W1[2 * k + 1, fidx[mk]] = 1.0 / len(markers)
        b1[2 * k] = -lo
        b1[2 * k + 1] = -hi
        for c, cls in enumerate(classes):
            t = TARGETS[name][cidx[cls]]
            wc = w * CLASS_WEIGHT.get((name, cls), 1.0)
            a = wc * (2 * t - 1) / (hi - lo)
            W2[c, 2 * k] += a
            W2[c, 2 * k + 1] -= a
            b[c] -= wc * t * t
    for c, cls in enumerate(classes):
        b[c] += BIAS.get(cls, 0.0)
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
