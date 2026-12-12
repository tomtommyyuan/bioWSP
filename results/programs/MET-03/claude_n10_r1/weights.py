import numpy as np

# Hand-set linear model: is a dried capillary whole-blood sample from 1 min after an
# exhaustive incremental cycling test (1) or from rest (0)?
#
# Each prior entry: (expected log2 fold change after/before, confidence 0..1).
# For feature j with spread s_j (doublings per unit of x) the expected class shift is
# dx = log2FC / s_j; the weight is the Fisher-style  conf * dx / (within-class variance),
# with within-class variance ~ 1 - dx^2/4 (x has unit total variance).
#
# Only the lactate / NADH axis is used: lactate, pyruvate, and the metabolites produced
# from lactate or by LDH/MDH under a high NADH/NAD+ ratio (2-hydroxybutyrate,
# 2-hydroxyglutarate, N-lactoyl-phenylalanine).
PRIOR = {
    "Lactic_acid": (3.5, 1.0),             # ~1 mM at rest -> ~10-15 mM at exhaustion
    "Pyruvic_acid": (1.0, 0.7),            # rises with glycolytic flux
    "2-Hydroxybutyric_acid": (0.4, 0.5),   # 2-ketobutyrate reduced by LDH at high NADH
    "Hydroxyglutaric_acid": (0.6, 0.3),    # L-2HG made by LDH/MDH under acidosis/high NADH
    "Lactoyl_Phenylalanine": (1.0, 0.5),   # CNDP2 product of lactate + Phe, rises fast
}

# s_j from TASK.md (standard deviation of log2 concentration, training samples)
S = {
    "Lactic_acid": 2.33,
    "Pyruvic_acid": 1.49,
    "2-Hydroxybutyric_acid": 0.71,
    "Hydroxyglutaric_acid": 1.17,
    "Lactoyl_Phenylalanine": 1.38,
}

# Considered and left out (weight 0), see FINAL.md: TCA acids (succinate, malate,
# fumarate, citrate, 2-oxoglutarate), alanine, purine breakdown (hypoxanthine, inosine,
# xanthine), acetyl-/free carnitine, catecholamines, cortisol, glucose, glycolytic
# phosphates, ketone bodies.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for name, (lfc, conf) in PRIOR.items():
        dx = float(np.clip(lfc / S[name], -1.6, 1.6))
        within_var = max(1.0 - dx * dx / 4.0, 0.3)
        w[idx[name]] = conf * dx / within_var
    sign = 1.0 if classes[1] == "after_exercise" else -1.0
    W0 = np.zeros((2, len(features)))
    W0[1] = sign * w / 2.0
    W0[0] = -sign * w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
