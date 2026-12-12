import numpy as np

# Hand-set prior-knowledge model (no fitting). Score = log-odds-like risk of
# assisted ventilation > 6 h, driven mostly by the antepartum risk of preterm
# birth / RDS: pre-existing diabetes and hypertension, prior fetal loss,
# extremes of maternal age, obesity / underweight, parity extremes.
#
# Assumed 2022 standardization (consistent with the percentiles in TASK.md):
#   MAGER  mean 29.6, sd 5.8     BMI mean 27.7, sd 6.9    PRIORLIVE mean 1.1, sd 1.3
AGE_M, AGE_S = 29.6, 5.8
BMI_M, BMI_S = 27.7, 6.9
PL_M, PL_S = 1.1, 1.3


def _z(v, m, s):
    return (v - m) / s


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ventilated_over_6h")
    D = len(features)

    W0 = np.zeros((2, D))
    b = np.zeros(2)

    # Linear log-odds contributions per standardized unit.
    # Binary indicators: z(1) ~ 9.4 for diabetes (prev ~1.2%), ~5.9 for HTN (~2.8%).
    lin = {
        "RF_PDIAB": 1.00 / 9.5,    # OR ~2.7 pregestational diabetes
        "RF_PHYPE": 0.70 / 6.0,    # OR ~2.0 chronic hypertension
        "PRIORDEAD": 0.55 / 5.9,   # OR ~1.7 per prior fetal death
        "PRIORTERM": 0.06,         # small effect of prior losses/terminations
        "missing__BMI": 0.25,      # unreported BMI: poorer care / documentation
    }
    for f, w in lin.items():
        if f in idx:
            W0[pos, idx[f]] = w

    # Hinge units: (input, direction, knot in raw units, mean, sd, weight)
    hinges = [
        ("MAGER", +1, 35.0, AGE_M, AGE_S, 0.35),     # advanced maternal age
        ("MAGER", -1, 21.0, AGE_M, AGE_S, 0.25),     # teen / young mother
        ("BMI", +1, 25.0, BMI_M, BMI_S, 0.18),       # overweight / obesity gradient
        ("BMI", -1, 18.5, BMI_M, BMI_S, 0.30),       # underweight
        ("PRIORLIVE", -1, 0.5, PL_M, PL_S, 0.25),    # nulliparity
        ("PRIORLIVE", +1, 3.0, PL_M, PL_S, 0.12),    # grand multiparity
    ]
    H = len(hinges)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, d, knot, m, s, w) in enumerate(hinges):
        W1[h, idx[f]] = d
        b1[h] = -d * _z(knot, m, s)
        W2[pos, h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
