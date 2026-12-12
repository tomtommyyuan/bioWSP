import numpy as np

# Approximate 2022 natality means / SDs, back-solved from the standardized
# medians and percentiles quoted in TASK.md (e.g. age median 30 -> +0.09,
# PRIORLIVE 0 -> -0.85 and 1 -> -0.10, diabetes prevalence ~1.2% -> -0.11).
STATS = {
    "MAGER": (29.5, 5.75),
    "BMI": (27.6, 6.8),
    "PRIORLIVE": (1.13, 1.33),
    "PRIORDEAD": (0.0136, 0.17),
    "PRIORTERM": (0.33, 0.69),
    "RF_PDIAB": (0.012, 0.109),
    "RF_PHYPE": (0.028, 0.165),
}


def z(name, raw):
    m, s = STATS[name]
    return (raw - m) / s


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("nicu")
    n = len(features)

    W0 = np.zeros((2, n))
    b = np.zeros(2)

    # Linear terms, written as log-odds per raw unit, converted to standardized units
    # (weight per std unit = log-OR per raw unit * SD).
    linear = {
        "RF_PDIAB": 1.05,   # pre-gestational diabetes: OR ~2.8 (hypoglycaemia, LGA, preterm)
        "RF_PHYPE": 0.75,   # chronic hypertension: OR ~2.1 (preeclampsia, FGR, iatrogenic preterm)
        "PRIORDEAD": 0.30,  # each prior fetal death
    }
    for f, w in linear.items():
        W0[pos, idx[f]] += w * STATS[f][1]
    # missing BMI: weaker reporting / less prenatal care -> slight risk
    W0[pos, idx["missing__BMI"]] += 0.10

    # Hinge units: relu(sign * (x - z(knot))), output weight = log-OR per raw unit * SD
    hinges = [
        # (feature, knot raw, direction, log-OR per raw unit beyond knot)
        ("MAGER", 35.0, +1, 0.045),   # advanced maternal age (incl. ART multiples)
        ("MAGER", 40.0, +1, 0.035),   # steeper at 40+
        ("MAGER", 21.0, -1, 0.045),   # young mothers
        ("BMI", 25.0, +1, 0.018),     # overweight/obesity, ~log-linear
        ("BMI", 35.0, +1, 0.010),     # steeper in class II/III obesity
        ("BMI", 18.5, -1, 0.040),     # underweight -> FGR / preterm
        ("PRIORLIVE", 1.0, -1, 0.15),  # nulliparity
        ("PRIORLIVE", 3.0, +1, 0.06),  # grand multiparity
        ("PRIORTERM", 0.0, +1, 0.08),  # prior losses/terminations (cervical, preterm risk)
        ("PRIORTERM", 3.0, +1, -0.06),  # flatten beyond 3
        ("PRIORDEAD", 2.0, +1, -0.15),  # flatten beyond 2
    ]
    H = len(hinges)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, knot, d, w) in enumerate(hinges):
        W1[h, idx[f]] = d
        b1[h] = -d * z(f, knot)
        W2[pos, h] = w * STATS[f][1]

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
