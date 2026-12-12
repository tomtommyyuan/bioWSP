import numpy as np

# Hand-set prognostic weights (log-odds of death within 5 years, per standardized unit).
LINEAR = {
    # all-cause death: age is the dominant driver in an older cohort
    "age_years": 0.35,
    "tumor_size_mm": 0.30,
    "positive_nodes": 0.65,
    "histologic_grade": 0.20,
    "er_positive": -0.15,
    "pr_positive": -0.15,
    "her2_positive": 0.15,
    "expr_ERBB2": 0.08,
    "expr_GRB7": 0.08,
    "expr_ESR1": -0.08,
    "expr_PGR": -0.08,
    # proliferation module (Oncotype/MammaPrint-like)
    "expr_MKI67": 0.07,
    "expr_AURKA": 0.09,
    "expr_BIRC5": 0.08,
    "expr_CCNB1": 0.08,
    "expr_MYBL2": 0.08,
    # favourable luminal genes
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.05,
    "expr_BAG1": -0.04,
    "expr_GSTM1": -0.04,
    # invasion / macrophage
    "expr_MMP11": 0.04,
    "expr_CD68": 0.05,
    # missingness: unknown values slightly more common in poorly staged cases
    "missing__tumor_size_mm": 0.10,
    "missing__positive_nodes": 0.15,
    "missing__histologic_grade": 0.05,
}

# Hidden units: (input, threshold, output weight)
#  - age risk accelerates in the elderly (all-cause mortality)
#  - very young age carries worse breast-cancer prognosis
#  - node effect saturates (roughly log(1+nodes))
HIDDEN = [
    ("age_years", 0.7, 0.6, +1.0),    # relu(age - 0.7) * 0.6  -> beyond ~70y
    ("age_years", 1.4, 0.6, +1.0),    # further acceleration beyond ~80y
    ("age_years", -1.6, 0.5, -1.0),   # relu(-1.6 - age) * 0.5 -> under ~40y
    ("positive_nodes", 0.5, -0.35, +1.0),  # flatten beyond ~4-5 nodes
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    d = len(features)
    W0 = np.zeros((2, d))
    for f, w in LINEAR.items():
        W0[1, idx[f]] = w
    b = np.zeros(2)

    H = len(HIDDEN)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, thr, w, sign) in enumerate(HIDDEN):
        W1[h, idx[f]] = sign
        b1[h] = -sign * thr
        W2[1, h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
