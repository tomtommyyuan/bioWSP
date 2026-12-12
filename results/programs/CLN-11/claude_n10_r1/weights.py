import numpy as np

# Hand-set log-odds contributions for NICU admission (class 1); class 0 logits stay 0.
# Inputs are standardized with the 2022 mean/sd (derived from the percentile table):
#   MAGER  ~ mean 29.5, sd 5.8 years     BMI ~ mean 27.5, sd 6.7
#   PRIORLIVE: 0 -> -0.85, 1 -> -0.10, 2 -> +0.65, 3 -> +1.40 (sd ~1.33)
#   PRIORDEAD: 0 -> -0.08, 1 -> +5.8 ;  RF_PDIAB: 0 -> -0.11, 1 -> +9.37 ; RF_PHYPE: 0 -> -0.17, 1 -> +5.80

LINEAR = {
    "RF_PDIAB": 1.30 / 9.48,     # pre-gestational diabetes: OR ~3.7 (NICU ~25-30% vs ~9%)
    "RF_PHYPE": 0.80 / 5.97,     # chronic hypertension: OR ~2.2
    "PRIORDEAD": 0.35 / 5.9,     # prior fetal death: OR ~1.4
    "PRIORTERM": 0.05,           # prior miscarriages/terminations: small per-event rise
    "missing__BMI": 0.10,        # unreported BMI: poorer-documented / less prenatal care
}

# (feature, sign, threshold, weight): unit = relu(sign*x - threshold), contribution = weight*unit
HINGES = [
    ("MAGER", +1, 0.95, 0.25),   # age above ~35, growing with age (AMA)
    ("MAGER", -1, 1.45, 0.15),   # teen mothers (< ~21)
    ("BMI", +1, 0.00, 0.13),     # overweight/obesity, rising with BMI
    ("BMI", -1, 1.20, 0.20),     # underweight (< ~19.5)
    ("PRIORLIVE", -1, 0.10, 0.20),  # nulliparity (first birth) -> 0.75 units
    ("PRIORLIVE", +1, 0.65, 0.10),  # high parity (3+ prior live births)
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("nicu")
    d = len(features)
    H = len(HINGES)

    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w

    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(HINGES):
        W1[h, idx[f]] = s
        b1[h] = -t
        W2[pos, h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
