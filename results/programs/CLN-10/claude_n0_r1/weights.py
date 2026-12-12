import numpy as np

# Hand-set prognostic weights (log-odds per standardized unit) for 5-year all-cause death.
LINEAR = {
    # clinical
    "age_years": 0.30,          # all-cause death rises with age
    "tumor_size_mm": 0.28,
    "positive_nodes": 0.50,     # strongest clinical factor; saturates (hidden hinge below)
    "histologic_grade": 0.22,
    "er_positive": -0.20,       # ER- disease relapses / kills early
    "pr_positive": -0.15,
    "her2_positive": 0.20,
    # HER2 amplicon
    "expr_ERBB2": 0.05,
    "expr_GRB7": 0.05,
    # hormone-receptor module (protective)
    "expr_ESR1": -0.05,
    "expr_PGR": -0.08,
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.06,
    "expr_BAG1": -0.04,
    # proliferation module (adverse)
    "expr_MKI67": 0.07,
    "expr_AURKA": 0.08,
    "expr_BIRC5": 0.08,
    "expr_CCNB1": 0.08,
    "expr_MYBL2": 0.08,
    # invasion / stroma / immune
    "expr_MMP11": 0.03,
    "expr_CD68": 0.05,
    "expr_GSTM1": -0.03,
    # missing measurement: slightly worse than the median fill implies
    "missing__tumor_size_mm": 0.10,
    "missing__positive_nodes": 0.15,
    "missing__histologic_grade": 0.05,
}

# Hidden hinge units: (feature, sign, threshold, output weight)
# unit = relu(sign * x[feature] - threshold); contributes weight * unit to the death logit.
HINGES = [
    ("age_years", +1.0, 0.4, 0.55),       # steeper rise in elderly (~>66 y): other-cause deaths
    ("age_years", -1.0, 1.6, 0.35),       # very young (<~40 y): aggressive disease
    ("positive_nodes", +1.0, 0.5, -0.28), # node effect flattens beyond ~4 nodes
    ("tumor_size_mm", +1.0, 2.0, -0.10),  # size effect flattens for very large tumours
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    d, pos, neg = len(features), cidx["died_within_5y"], cidx["alive_at_5y"]

    W0 = np.zeros((2, d))
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b = np.zeros(2)

    H = len(HINGES)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(HINGES):
        W1[h, idx[f]] = s
        b1[h] = -t
        W2[pos, h] = w
    _ = neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
