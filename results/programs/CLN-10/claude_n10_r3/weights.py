import numpy as np

# Hand-set prognostic model for 5-year all-cause mortality after breast-cancer diagnosis.
# Units: log-odds contribution per standardized unit of each input.

LINEAR = {
    # Age: all-cause death rises steeply with age (background mortality); hinges below add
    # extra risk for the very old and for very young (aggressive disease) patients.
    "age_years": 0.50,
    "tumor_size_mm": 0.30,
    # positive_nodes handled by a piecewise-linear (log-like) hidden-layer transform
    "histologic_grade": 0.22,
    "er_positive": -0.18,
    "pr_positive": -0.15,
    "her2_positive": 0.15,
    "expr_ERBB2": 0.04,
    "expr_GRB7": 0.04,
    "expr_ESR1": -0.08,
    "expr_PGR": -0.06,
    # proliferation module (Oncotype/genomic-grade style), split across five correlated genes
    "expr_MKI67": 0.06,
    "expr_AURKA": 0.07,
    "expr_BIRC5": 0.07,
    "expr_CCNB1": 0.06,
    "expr_MYBL2": 0.06,
    # oestrogen-related good-prognosis genes
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.05,
    "expr_BAG1": -0.04,
    # invasion / immune
    "expr_MMP11": 0.03,
    "expr_CD68": 0.04,
    "expr_GSTM1": -0.03,
    # missing measurements (filled with median): mild extra risk (unstaged / less worked-up)
    "missing__tumor_size_mm": 0.20,
    "missing__positive_nodes": 0.25,
    "missing__histologic_grade": 0.10,
}

# Hidden ReLU units: (feature, sign, threshold, weight to death logit)
# unit = relu(sign * (x - threshold))
# Nodes: standardized z ~ -0.49 + n/4.1. Target: 0 nodes 0, 1 node +0.5, 4 nodes +0.95,
# 15 nodes +1.6, then flat.
_NODE_Z = lambda n: -0.48 + n / 4.1
HIDDEN = [
    ("positive_nodes", +1, _NODE_Z(0), 2.05),
    ("positive_nodes", +1, _NODE_Z(1), 0.60 - 2.05),
    ("positive_nodes", +1, _NODE_Z(4), 0.25 - 0.60),
    ("positive_nodes", +1, _NODE_Z(15), 0.00 - 0.25),
    # old age (> ~74 y): accelerating background mortality
    ("age_years", +1, 1.0, 0.40),
    # young age (< ~41 y): aggressive disease
    ("age_years", -1, -1.5, 0.40),
    # very large tumours: taper the linear size effect
    ("tumor_size_mm", +1, 2.0, -0.10),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    d = len(features)
    death = classes.index("died_within_5y")

    W0 = np.zeros((2, d))
    for f, w in LINEAR.items():
        W0[death, idx[f]] = w
    b = np.zeros(2)

    H = len(HIDDEN)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (f, s, t, w) in enumerate(HIDDEN):
        W1[j, idx[f]] = s
        b1[j] = -s * t
        W2[death, j] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
