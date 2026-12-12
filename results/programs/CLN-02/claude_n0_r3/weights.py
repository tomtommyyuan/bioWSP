import numpy as np

# Hand-set early-warning score for sepsis (PhysioNet 2019 style hourly data).
# Every hidden unit is a hinge on one variable: z = dir * (x - threshold) / scale.
# Each risk term contributes weight * min(relu(z), cap), built from two ReLUs:
#     weight * relu(z) - weight * relu(z - cap)
# so extreme or erroneous values cannot dominate the score.
# Everything goes into logit[1]; logit[0] stays 0, so score = logit[1].

# (variable, direction, threshold, scale, weight, cap)
HINGES = [
    # time in ICU: hourly sepsis prevalence rises steeply with length of stay
    ("ICULOS", +1, 0.0, 24.0, 0.9, 1.0),     # first day
    ("ICULOS", +1, 24.0, 48.0, 0.7, 1.0),    # days 2-3
    ("ICULOS", +1, 72.0, 120.0, 0.4, 1.0),   # later
    # longer hospital stay before ICU (HospAdmTime negative)
    ("HospAdmTime", -1, -6.0, 72.0, 0.3, 1.0),
    # SIRS / qSOFA vital signs
    ("HR", +1, 90.0, 30.0, 0.7, 1.5),
    ("Temp", +1, 37.5, 1.0, 0.6, 2.0),
    ("Temp", -1, 36.3, 1.0, 0.4, 2.0),
    ("Resp", +1, 20.0, 8.0, 0.5, 1.5),
    ("MAP", -1, 70.0, 12.0, 0.4, 1.5),
    ("SBP", -1, 100.0, 20.0, 0.3, 1.5),
    ("O2Sat", -1, 94.0, 5.0, 0.2, 2.0),
    ("FiO2", +1, 0.3, 0.3, 0.4, 2.0),
    # inflammation
    ("WBC", +1, 12.0, 8.0, 0.5, 1.5),
    ("WBC", -1, 4.0, 2.5, 0.4, 1.5),
    # perfusion / acid-base
    ("Lactate", +1, 1.8, 2.0, 0.6, 2.0),
    ("HCO3", -1, 22.0, 6.0, 0.2, 1.5),
    ("pH", -1, 7.35, 0.1, 0.2, 1.5),
    ("BaseExcess", -1, -3.0, 6.0, 0.15, 1.5),
    # organ dysfunction (SOFA components)
    ("Platelets", -1, 150.0, 75.0, 0.4, 1.7),
    ("Creatinine", +1, 1.2, 1.5, 0.3, 2.0),
    ("BUN", +1, 20.0, 25.0, 0.4, 2.0),
    ("Bilirubin_total", +1, 1.2, 2.0, 0.3, 2.0),
    ("PTT", +1, 40.0, 20.0, 0.2, 1.5),
    ("Glucose", +1, 140.0, 80.0, 0.1, 1.5),
    ("Hgb", -1, 10.0, 2.0, 0.1, 1.5),
    # age
    ("Age", +1, 45.0, 30.0, 0.2, 1.3),
]

# linear terms on "measured this hour" (missing indicator = 0) for labs:
# frequent lab draws mark a sicker, actively worked-up patient; lactate and
# WBC draws in particular accompany a suspected infection work-up.
LAB_MEASURED_BONUS = {
    "Lactate": 0.35,
    "WBC": 0.08,
    "Platelets": 0.04,
    "Creatinine": 0.04,
    "BUN": 0.04,
    "Bilirubin_total": 0.06,
    "pH": 0.05,
    "PaCO2": 0.03,
    "HCO3": 0.03,
    "BaseExcess": 0.03,
    "Hct": 0.02,
    "Hgb": 0.02,
    "Glucose": 0.02,
    "Potassium": 0.02,
    "Magnesium": 0.02,
    "Phosphate": 0.02,
    "Calcium": 0.02,
    "Chloride": 0.02,
    "PTT": 0.03,
    "Fibrinogen": 0.04,
    "AST": 0.04,
    "Alkalinephos": 0.03,
}

INTERCEPT = -4.3


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("sepsis")

    W1_rows, b1, W2_vals = [], [], []
    for name, d, thr, scale, w, cap in HINGES:
        i = idx[name]
        row = np.zeros(D)
        row[i] = d / scale
        base = -d * thr / scale
        # relu(z)
        W1_rows.append(row.copy()); b1.append(base); W2_vals.append(w)
        # -relu(z - cap)
        W1_rows.append(row.copy()); b1.append(base - cap); W2_vals.append(-w)

    W1 = np.array(W1_rows, dtype=np.float64)
    b1 = np.array(b1, dtype=np.float64)
    H = W1.shape[0]
    assert H <= 64, H
    W2 = np.zeros((len(classes), H))
    W2[pos] = np.array(W2_vals)

    W0 = np.zeros((len(classes), D))
    b = np.zeros(len(classes))
    for name, bonus in LAB_MEASURED_BONUS.items():
        mi = idx[name + "_missing"]
        # measured -> indicator 0 -> +bonus; written as bonus*(1 - m)
        W0[pos, mi] = -bonus
        b[pos] += bonus
    b[pos] += INTERCEPT

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
