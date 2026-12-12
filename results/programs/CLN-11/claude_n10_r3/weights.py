import numpy as np

# Approximate 2022 natality standardization (inferred from the percentile table in TASK.md)
# value -> z = (value - mean) / sd
MEAN = {"MAGER": 29.5, "BMI": 27.5, "PRIORLIVE": 1.13, "PRIORDEAD": 0.0136, "PRIORTERM": 0.33}
SD = {"MAGER": 5.9, "BMI": 6.4, "PRIORLIVE": 1.33, "PRIORDEAD": 0.17, "PRIORTERM": 0.69}
# a 0 -> 1 change of the indicators, in standardized units (from the table)
DIAB_STEP = 9.48
HYPE_STEP = 5.97


def z(name, v):
    return (v - MEAN[name]) / SD[name]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("nicu")
    n = len(features)

    # ---- linear part: log-odds per standardized unit -------------------------------
    lin = np.zeros(n)
    lin[idx["RF_PDIAB"]] = 1.30 / DIAB_STEP      # pregestational diabetes, OR ~3.7
    lin[idx["RF_PHYPE"]] = 0.80 / HYPE_STEP      # chronic hypertension, OR ~2.2
    lin[idx["PRIORDEAD"]] = 0.35 * SD["PRIORDEAD"]  # ~+0.35 log-odds per prior fetal death
    lin[idx["PRIORTERM"]] = 0.07 * SD["PRIORTERM"]  # ~+0.07 per prior other termination
    lin[idx["missing__BMI"]] = 0.30             # unreported BMI: weaker records / care

    # ---- hidden hinge units for U / threshold shapes ---------------------------------
    units = []  # (feature, sign, knot_value, log-odds slope per raw unit)
    # maternal age: rises above ~32, steeper above ~38; rises below ~23
    units.append(("MAGER", +1, 32.0, 0.030))
    units.append(("MAGER", +1, 38.0, 0.030))
    units.append(("MAGER", -1, 23.0, 0.035))
    # BMI: rises above ~25 (obesity), slight rise when underweight
    units.append(("BMI", +1, 25.0, 0.022))
    units.append(("BMI", -1, 19.5, 0.040))
    # parity: nulliparous slightly higher than para 1, grand multiparity higher
    units.append(("PRIORLIVE", -1, 1.0, 0.14))
    units.append(("PRIORLIVE", +1, 2.0, 0.08))

    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, sgn, knot, slope_raw) in enumerate(units):
        k = z(f, knot)
        # relu(sgn * (x - k)) in z units
        W1[h, idx[f]] = sgn
        b1[h] = -sgn * k
        W2[pos, h] = slope_raw * SD[f]   # convert per-raw-unit slope to per-z slope

    W0 = np.zeros((2, n))
    W0[pos] = lin
    b = np.zeros(2)
    b[pos] = -2.3
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
