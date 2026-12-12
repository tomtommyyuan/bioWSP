import numpy as np

# Approximate 2022 natality means / SDs (raw units), inferred from the standardized
# percentile table in TASK.md and general knowledge of US birth data.
STATS = {
    "MAGER": (29.5, 5.8),
    "BMI": (27.6, 6.9),
    "PRIORLIVE": (1.13, 1.33),
    "PRIORDEAD": (0.014, 0.17),
    "PRIORTERM": (0.44, 0.92),
    "RF_PDIAB": (0.011, 0.105),
    "RF_PHYPE": (0.029, 0.167),
}

# Log-odds per raw unit (linear part), from perinatal epidemiology:
LINEAR = {
    "RF_PDIAB": 1.00,   # pre-gestational diabetes: OR ~2.7 (preterm, RDS, macrosomia, anomalies)
    "RF_PHYPE": 0.75,   # chronic hypertension: OR ~2.1 (superimposed preeclampsia, iatrogenic preterm)
    "PRIORTERM": 0.08,  # prior losses/terminations: modest preterm-birth association
}

# Hinge terms: (feature, knot, direction, log-odds per raw unit beyond knot)
#   direction +1 -> relu(raw - knot), -1 -> relu(knot - raw)
HINGES = [
    ("MAGER", 32.0, +1, 0.040),   # advanced maternal age
    ("MAGER", 40.0, +1, 0.040),   # extra steepening at very advanced age
    ("MAGER", 22.0, -1, 0.030),   # teenage / very young mothers
    ("BMI", 25.0, +1, 0.025),     # overweight / obesity
    ("BMI", 40.0, +1, 0.015),     # extra for class III obesity
    ("BMI", 19.0, -1, 0.040),     # underweight
    ("PRIORLIVE", 1.0, -1, 0.12), # nulliparity vs para 1
    ("PRIORLIVE", 3.0, +1, 0.08), # grand multiparity
    ("PRIORDEAD", 0.0, +1, 0.50), # first prior fetal death
    ("PRIORDEAD", 1.0, +1, -0.25),# saturate: half slope beyond one prior fetal death
]

MISSING = {
    "missing__BMI": 0.05,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ventilated_over_6h")
    n = len(features)

    W0 = np.zeros((2, n))
    b = np.zeros(2)

    for f, beta in LINEAR.items():
        _, sd = STATS[f]
        W0[pos, idx[f]] += beta * sd  # beta per raw unit -> per standardized unit
    for f, beta in MISSING.items():
        if f in idx:
            W0[pos, idx[f]] += beta

    H = len(HINGES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, knot, d, beta) in enumerate(HINGES):
        mean, sd = STATS[f]
        # raw = x * sd + mean ; unit = relu(d * (raw - knot))
        W1[h, idx[f]] = d * sd
        b1[h] = d * (mean - knot)
        W2[pos, h] = beta

    b[pos] = -4.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
