import numpy as np

# Approximate raw-unit (mean, sd) of each standardized input, inferred from the
# percentile table in TASK.md (e.g. MAGER: 18 y at -1.99, 42 y at +2.17).
SCALE = {
    "MAGER": (29.5, 5.77),
    "BMI": (27.7, 6.8),
    "PRIORLIVE": (1.13, 1.33),
    "PRIORDEAD": (0.0136, 0.17),
    "PRIORTERM": (0.33, 0.69),
    "RF_PDIAB": (0.0115, 0.1055),   # prevalence ~1.2 %
    "RF_PHYPE": (0.028, 0.165),     # prevalence ~2.8 %
}

# Linear log-odds per raw unit (prior knowledge of perinatal risk).
LINEAR = {
    "RF_PDIAB": 1.05,    # pre-gestational diabetes: NICU OR ~2.5-3
    "RF_PHYPE": 0.75,    # chronic hypertension: NICU OR ~2 (preeclampsia, preterm, FGR)
    "PRIORDEAD": 0.45,   # prior fetal death: preterm / stillbirth recurrence risk
    "PRIORTERM": 0.07,   # prior losses/terminations: modest preterm risk
}
LINEAR_MISSING = {
    "missing__BMI": 0.05,  # unreported BMI: slightly worse-documented care
}

# Hinge terms: (feature, threshold raw, direction, log-odds per raw unit beyond threshold)
# direction +1: relu(x - t); -1: relu(t - x)
HINGES = [
    ("MAGER", 32.0, +1, 0.05),     # advanced maternal age (also more twins / IVF)
    ("MAGER", 23.0, -1, 0.035),    # teen / young mothers: preterm birth
    ("BMI", 25.0, +1, 0.022),      # overweight/obesity: GDM, preeclampsia, macrosomia
    ("BMI", 19.0, -1, 0.04),       # underweight: preterm, growth restriction
    ("PRIORLIVE", 1.0, -1, 0.12),  # nulliparity
    ("PRIORLIVE", 3.0, +1, 0.08),  # grand multiparity
    ("PRIORDEAD", 1.0, +1, -0.25), # saturate repeated fetal deaths
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("nicu")
    D = len(features)
    H = len(HINGES)

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    for f, beta in LINEAR.items():
        mean, sd = SCALE[f]
        W0[pos, idx[f]] += beta * sd
    for f, beta in LINEAR_MISSING.items():
        W0[pos, idx[f]] += beta

    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, t, d, beta) in enumerate(HINGES):
        mean, sd = SCALE[f]
        ts = (t - mean) / sd
        # relu(d * (x_raw - t)) = sd * relu(d * (x_std - ts))
        W1[h, idx[f]] = d
        b1[h] = -d * ts
        W2[pos, h] = beta * sd

    b[pos] = np.log(3304 / 33120)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
