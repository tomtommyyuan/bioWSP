import numpy as np

# Hand-set log-odds contributions (per training SD of each standardized input)
# for death from any cause within 5 years of a breast-cancer diagnosis.
LINEAR = {
    # clinical
    "age_years": 0.50,          # all-cause mortality rises steeply with age
    "tumor_size_mm": 0.25,
    "positive_nodes": 0.85,     # slope over 0-3 nodes; flattened by hinges below
    "histologic_grade": 0.12,
    "er_positive": -0.15,       # ER-negative disease dominates early deaths
    "pr_positive": -0.15,
    "her2_positive": 0.12,      # largely pre-trastuzumab era
    # HER2 amplicon
    "expr_ERBB2": 0.06,
    "expr_GRB7": 0.06,
    # hormone-receptor / luminal group (favourable)
    "expr_ESR1": -0.05,
    "expr_PGR": -0.08,
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.05,
    # proliferation module (unfavourable)
    "expr_MKI67": 0.07,
    "expr_AURKA": 0.07,
    "expr_BIRC5": 0.07,
    "expr_CCNB1": 0.07,
    "expr_MYBL2": 0.07,
    # others (Oncotype-style directions)
    "expr_BAG1": -0.03,
    "expr_MMP11": 0.03,
    "expr_CD68": 0.05,
    "expr_GSTM1": -0.03,
    # missingness: unrecorded staging tends to go with worse / older cases
    "missing__tumor_size_mm": 0.15,
    "missing__positive_nodes": 0.15,
    "missing__histologic_grade": 0.0,
}

# Hinge units: (feature, sign, threshold, output weight)
#   unit = relu(sign * x[feature] - threshold)
HINGES = [
    ("age_years", +1.0, 0.8, 0.40),       # extra risk beyond ~72 years
    ("age_years", -1.0, 1.3, 0.25),       # very young (< ~44 y): aggressive disease
    ("positive_nodes", +1.0, 0.24, -0.58),  # beyond ~3 nodes slope drops (log-like)
    ("positive_nodes", +1.0, 1.9, -0.16),   # beyond ~10 nodes flatter still
    ("tumor_size_mm", +1.0, 1.5, -0.10),    # size effect saturates for huge tumours
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    d = len(features)
    pos = classes.index("died_within_5y")
    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    H = len(HINGES)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(HINGES):
        W1[h, idx[f]] = s
        b1[h] = -t
        W2[pos, h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
