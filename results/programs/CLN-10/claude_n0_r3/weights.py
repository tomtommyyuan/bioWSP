import numpy as np

# Hand-set prognostic model for all-cause death within 5 years of a breast-cancer diagnosis.
# Inputs are standardized (training mean/SD); weights are approximate log-odds per SD,
# taken from published prognostic knowledge (NPI-like clinical factors, Oncotype-like gene
# modules, and the strong effect of age on all-cause mortality). No fitting of any kind.

LINEAR = {
    # clinical
    "age_years": 0.45,          # all-cause death rises steeply with age
    "tumor_size_mm": 0.28,
    "positive_nodes": 0.95,     # strongest tumour factor; saturated by hidden unit below
    "histologic_grade": 0.18,
    "er_positive": -0.18,       # ER- tumours have higher early (<5y) mortality
    "pr_positive": -0.10,
    "her2_positive": 0.15,      # largely pre-trastuzumab era cohort
    # proliferation module (Oncotype-like, weighted heavily)
    "expr_MKI67": 0.08,
    "expr_AURKA": 0.09,
    "expr_BIRC5": 0.08,
    "expr_CCNB1": 0.08,
    "expr_MYBL2": 0.07,
    # HER2 amplicon
    "expr_ERBB2": 0.06,
    "expr_GRB7": 0.06,
    # oestrogen module (protective)
    "expr_ESR1": -0.06,
    "expr_PGR": -0.06,
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.06,
    # others
    "expr_BAG1": -0.04,
    "expr_MMP11": 0.05,
    "expr_CD68": 0.05,
    "expr_GSTM1": -0.03,
    # missingness: no strong prior
    "missing__tumor_size_mm": 0.0,
    "missing__positive_nodes": 0.10,
    "missing__histologic_grade": 0.0,
}

# hidden units: (feature, sign, threshold, output weight)
# relu(sign * (x - threshold)) * weight added to the death logit
HIDDEN = [
    ("positive_nodes", 1.0, 0.0, -0.55),   # diminishing returns beyond ~2 nodes
    ("tumor_size_mm", 1.0, 1.5, -0.12),    # diminishing returns for very large tumours
    ("age_years", 1.0, 0.6, 0.45),         # extra all-cause risk above ~70 years
    ("age_years", -1.0, -1.6, 0.35),       # very young women (<~40) have worse cancer outcomes
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    d = classes.index("died_within_5y")
    a = classes.index("alive_at_5y")

    W0 = np.zeros((2, n))
    for f, w in LINEAR.items():
        W0[d, idx[f]] = w / 2.0
        W0[a, idx[f]] = -w / 2.0
    b = np.zeros(2)
    b[d], b[a] = -0.6, 0.6

    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(HIDDEN):
        W1[h, idx[f]] = s
        b1[h] = -s * t
        W2[d, h] = w / 2.0
        W2[a, h] = -w / 2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
