import numpy as np

# Hand-set early-warning score for sepsis (Sepsis-3 onset within ~6 h).
# score = logit(sepsis) - logit(no_sepsis), built as an additive sum of
# clinically motivated, capped "abnormality" terms (hinge functions realised
# with ReLU hidden units), plus linear terms for demographics, ICU time and
# measurement intensity. Weights are approximate log-odds per unit.

# Hinge terms: (variable, direction, threshold, cap_threshold, weight per unit)
#   direction +1: w * (clip(x, thr, cap) - thr)   -> rises above thr, flat beyond cap
#   direction -1: w * (thr - clip(x, cap, thr))   -> rises below thr, flat beyond cap
HINGES = [
    # --- SIRS / vital signs ---
    ("HR",          +1,  90.0, 150.0, 0.020),   # tachycardia; 120 bpm -> +0.6
    ("Temp",        +1,  37.5,  40.0, 0.60),    # fever; 39 C -> +0.9
    ("Temp",        -1,  36.3,  34.5, 0.50),    # hypothermia
    ("Resp",        +1,  20.0,  40.0, 0.050),   # tachypnoea; 30 -> +0.5
    ("SBP",         -1, 110.0,  60.0, 0.012),   # hypotension
    ("MAP",         -1,  70.0,  40.0, 0.030),   # SOFA cardiovascular (MAP < 70)
    ("O2Sat",       -1,  95.0,  80.0, 0.040),   # hypoxaemia
    ("FiO2",        +1,  0.21,  1.00, 1.50),    # oxygen requirement (SOFA resp proxy)
    # --- infection / inflammation ---
    ("WBC",         +1,  12.0,  40.0, 0.040),   # leukocytosis
    ("WBC",         -1,   4.0,   0.0, 0.15),    # leukopenia
    # --- hypoperfusion / acid-base ---
    ("Lactate",     +1,   1.5,   8.0, 0.30),
    ("HCO3",        -1,  22.0,  10.0, 0.050),
    ("pH",          -1,  7.35,  7.00, 3.0),
    # --- organ dysfunction (SOFA components) ---
    ("Creatinine",  +1,   1.2,   5.0, 0.25),    # renal
    ("BUN",         +1,  20.0, 100.0, 0.010),
    ("Platelets",   -1, 150.0,   0.0, 0.005),   # coagulation; 50 -> +0.5
    ("Bilirubin_total", +1, 1.2, 10.0, 0.15),   # liver
    ("PTT",         +1,  36.0, 100.0, 0.008),
    # --- time already spent in hospital before ICU (hours, negative) ---
    ("HospAdmTime", -1,   0.0, -240.0, 0.0025),
]

# Linear terms on raw values.
LINEAR = {
    "Age": 0.008,        # older -> higher risk
    "Gender": 0.10,      # male slightly higher incidence
    "ICULOS": 0.035,     # risk rises with time in ICU (slope tapered below)
}

# ICULOS slope changes (hinges added on top of the linear 0.035/h):
#   0-24 h: 0.035/h, 24-100 h: 0.012/h, 100-300 h: 0.002/h, >300 h: flat
ICULOS_KNOTS = [(24.0, -0.023), (100.0, -0.010), (300.0, -0.002)]

# Measurement-intensity terms on the *_missing indicators (1 = not measured
# this hour). A negative weight means "measured this hour" raises the score.
MISSING = {
    "Lactate": -0.30,    # lactate drawn -> sepsis work-up under way
    "WBC": -0.10,
    "Creatinine": -0.05,
    "Platelets": -0.05,
    "Bilirubin_total": -0.05,
    "pH": -0.10,
    "FiO2": -0.10,
    "Temp": -0.10,
    "HR": -0.10,
    "Resp": -0.05,
}


def build(features, classes):
    features = list(features)
    classes = list(classes)
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("sepsis")

    # Hidden units
    rows_W1, rows_b1, w2 = [], [], []

    def relu_unit(var, sign, thr, weight):
        # unit = relu(sign * (x - thr)); contributes weight * unit to the score
        r = np.zeros(D)
        r[idx[var]] = sign
        rows_W1.append(r)
        rows_b1.append(-sign * thr)
        w2.append(weight)

    for var, d, thr, cap, w in HINGES:
        # w * (relu(d*(x-thr)) - relu(d*(x-cap)))
        relu_unit(var, d, thr, w)
        relu_unit(var, d, cap, -w)

    for knot, dw in ICULOS_KNOTS:
        relu_unit("ICULOS", +1, knot, dw)

    W1 = np.array(rows_W1, dtype=np.float64)
    b1 = np.array(rows_b1, dtype=np.float64)
    H = W1.shape[0]
    assert 1 <= H <= 64, H
    W2 = np.zeros((len(classes), H))
    W2[pos] = np.array(w2)

    W0 = np.zeros((len(classes), D))
    for var, w in LINEAR.items():
        W0[pos, idx[var]] = w
    for var, w in MISSING.items():
        W0[pos, idx[var + "_missing"]] = w

    # Bias: a 60-year-old with normal values at ICU hour 24, with nothing
    # measured this hour, scores about -4.2 (base rate ~2%).
    ref = (0.008 * 60 + 0.05 + 0.035 * 24 + sum(MISSING.values()))
    b = np.zeros(len(classes))
    b[pos] = -4.2 - ref

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
