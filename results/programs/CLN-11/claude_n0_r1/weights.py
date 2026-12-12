import numpy as np

# Hand-set log-odds model of NICU admission from antepartum maternal variables.
# Standardization constants (raw = mean + sd * x) were inferred by hand from the
# percentile table in TASK.md (e.g. age median 30 -> +0.09, 1st pct 18 -> -1.99).
SCALE = {
    "MAGER": (29.5, 5.8),
    "BMI": (27.7, 6.7),
    "PRIORLIVE": (1.13, 1.33),
    "PRIORDEAD": (0.0136, 0.170),
    "PRIORTERM": (0.33, 0.69),
    "RF_PDIAB": (0.0113, 0.1055),
    "RF_PHYPE": (0.029, 0.1675),
}

# Linear terms: log-odds per RAW unit.
LINEAR = {
    "RF_PDIAB": 1.20,    # pregestational diabetes: NICU OR ~3
    "RF_PHYPE": 0.70,    # chronic hypertension: OR ~2
    "PRIORDEAD": 0.45,   # prior fetal death
    "PRIORTERM": 0.07,   # prior miscarriages / terminations
    "BMI": 0.0,
    "MAGER": 0.0,
    "PRIORLIVE": 0.0,
}

# Hinge terms: (feature, direction, raw threshold, log-odds slope per raw unit)
# direction +1: relu(raw - t); direction -1: relu(t - raw)
HINGES = [
    ("BMI", +1, 25.0, 0.025),      # overweight / obesity, rising to ~+0.6 at BMI 50
    ("BMI", +1, 40.0, 0.010),      # extra for class III obesity
    ("BMI", -1, 18.5, 0.05),       # underweight
    ("MAGER", -1, 25.0, 0.03),     # young / teen mothers
    ("MAGER", +1, 32.0, 0.035),    # advanced maternal age
    ("MAGER", +1, 40.0, 0.04),     # very advanced maternal age
    ("PRIORLIVE", -1, 1.0, 0.20),  # nulliparity
    ("PRIORLIVE", +1, 2.0, 0.08),  # multiparity / grand multiparity
    ("PRIORDEAD", +1, 1.0, -0.20), # saturate repeated fetal deaths
]

MISSING = {
    "missing__BMI": 0.05,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["nicu"]
    d = len(features)

    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for f, beta in LINEAR.items():
        mean, sd = SCALE[f]
        W0[pos, idx[f]] += beta * sd
        b[pos] += beta * mean
    for f, w in MISSING.items():
        if f in idx:
            W0[pos, idx[f]] += w
    b[pos] += -2.3  # base rate ~9%

    H = len(HINGES)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, slope) in enumerate(HINGES):
        mean, sd = SCALE[f]
        # s * (raw - t) = s*sd*x + s*(mean - t)
        W1[h, idx[f]] = s * sd
        b1[h] = s * (mean - t)
        W2[pos, h] = slope

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
