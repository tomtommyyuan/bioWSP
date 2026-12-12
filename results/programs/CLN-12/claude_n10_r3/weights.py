import numpy as np

# Hand-set log-odds model for >6h assisted ventilation from antepartum variables.
# Score is placed entirely on logit[1]; logit[0] = 0.
# Indicator scaling (from TASK.md table): a 0/1 indicator x maps to (x - mean)/sd;
# RF_PDIAB: 1 -> ~ +9.4 (one unit ~ 1/9.5 of the indicator), RF_PHYPE: 1 -> ~ +5.8,
# PRIORDEAD: 1 -> ~ +5.8.

LINEAR = {
    "MAGER": 0.05,       # mild monotone increase with age
    "BMI": 0.12,         # obesity -> preterm / diabetes / hypertensive disorders
    "PRIORLIVE": 0.0,    # U-shape handled by hidden units
    "PRIORDEAD": 0.08,   # one prior fetal death ~ +0.47 log-odds
    "PRIORTERM": 0.06,   # prior losses/terminations: mild preterm risk
    "RF_PDIAB": 0.15,    # pre-gestational diabetes ~ +1.4 log-odds
    "RF_PHYPE": 0.17,    # chronic hypertension ~ +1.0 log-odds
    "missing__BMI": 0.15,
}

# hidden units: (feature, sign, threshold, output weight)  -> w * relu(sign*x - thr)
HIDDEN = [
    ("MAGER", +1, 1.5, 0.30),     # age >= ~38-39
    ("MAGER", -1, 1.5, 0.15),     # age <= ~20
    ("BMI", +1, 1.0, 0.10),       # BMI >= ~34, extra for severe obesity
    ("BMI", -1, 1.2, 0.10),       # underweight
    ("PRIORLIVE", -1, 0.5, 0.40), # nulliparous (0 -> z=-0.85)
    ("PRIORLIVE", +1, 1.5, 0.15), # grand multiparity
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ventilated_over_6h")
    n = len(features)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        if f in idx:
            W0[pos, idx[f]] = w
    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (f, s, t, w) in enumerate(HIDDEN):
        W1[j, idx[f]] = s
        b1[j] = -t
        W2[pos, j] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
