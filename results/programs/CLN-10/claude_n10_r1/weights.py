import numpy as np

# Hand-set prognostic model for 5-year all-cause mortality after breast-cancer diagnosis.
# Score = logit(died) - logit(alive); only logits[1] carries weights, logits[0] = 0.
# Inputs are standardized (approx. age sd ~13y around ~61y, nodes sd ~4 around ~2).

LINEAR = {
    "age_years": 0.35,        # all-cause death rises with age
    "tumor_size_mm": 0.30,
    "positive_nodes": 0.30,
    "histologic_grade": 0.22,
    "er_positive": -0.12,       # ER- disease relapses/dies early
    "pr_positive": -0.12,
    "her2_positive": 0.15,
    "expr_ERBB2": 0.05,
    "expr_GRB7": 0.07,
    "expr_ESR1": -0.08,
    "expr_PGR": -0.08,
    # proliferation module (highly correlated; spread the weight)
    "expr_MKI67": 0.05,
    "expr_AURKA": 0.08,
    "expr_BIRC5": 0.07,
    "expr_CCNB1": 0.07,
    "expr_MYBL2": 0.07,
    # oncotype-like modules
    "expr_BCL2": -0.10,
    "expr_SCUBE2": -0.06,
    "expr_BAG1": -0.04,
    "expr_MMP11": 0.04,
    "expr_CD68": 0.04,
    "expr_GSTM1": -0.04,
    "missing__tumor_size_mm": 0.10,
    "missing__positive_nodes": 0.15,
    "missing__histologic_grade": 0.05,
}

# hidden units: (feature, sign inside relu, threshold, output weight)
# unit = relu(sign*x - threshold) ... implemented as relu(s*x + b1)
HIDDEN = [
    ("age_years", 1.0, -0.6, 0.60),       # extra risk beyond ~69 years (competing mortality)
    ("age_years", -1.0, -1.7, 0.25),      # very young (<~39) slightly worse
    ("positive_nodes", 1.0, 0.45, 2.0),   # node-positive step: 0 -> >=1 node
    ("positive_nodes", 1.0, 0.20, -2.0),  #   (caps the step at ~0.5 logit)
    ("positive_nodes", 1.0, -1.5, -0.12), # diminishing returns at very high counts
    ("tumor_size_mm", 1.0, -2.0, -0.12),  # diminishing returns for very large tumours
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
    for h, (f, s, c, w) in enumerate(HIDDEN):
        W1[h, idx[f]] = s
        b1[h] = c
        W2[1, h] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
