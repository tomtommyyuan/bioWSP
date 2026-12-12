"""Hand-written hourly sepsis early-warning score (no training).

Model: logits = W0 @ x + b + W2 @ relu(W1 @ x + b1); score = logits[1] - logits[0].
All sepsis evidence goes into logit 1 (logit 0 is kept at zero), so the score is a
sum of hand-set log-odds contributions:
  * linear terms (W0) for age, sex, ICU time and "lab drawn this hour" indicators;
  * hinge terms (hidden ReLU units) that add risk only once a value leaves the normal
    range (fever, tachycardia, tachypnoea, hypotension, hypoxaemia, high lactate,
    leukocytosis/leukopenia, thrombocytopenia, renal and liver dysfunction, acidosis ...),
    each capped by a second, opposite hinge so implausible values cannot dominate.
"""
import numpy as np


# (variable, direction, threshold, slope, cap_at)
#   direction 'hi': contribution = slope * (min(x, cap_at) - threshold)+
#   direction 'lo': contribution = slope * (threshold - max(x, cap_at))+
# slope is in log-odds per unit of the variable.
HINGES = [
    # --- vital signs (SIRS / qSOFA / NEWS-like) ---
    ("Temp",            "hi", 37.6,  0.80, 39.8),   # fever: +0.8 per deg C above 37.6
    ("Temp",            "lo", 36.2,  0.60, 34.5),   # hypothermia
    ("HR",              "hi", 90.0,  0.022, 150.0), # tachycardia: 120 bpm -> +0.66
    ("Resp",            "hi", 20.0,  0.055, 40.0),  # tachypnoea: 30/min -> +0.55
    ("MAP",             "lo", 70.0,  0.030, 40.0),  # hypotension (SOFA cardiovascular)
    ("SBP",             "lo", 100.0, 0.010, 60.0),  # qSOFA SBP <= 100
    ("O2Sat",           "lo", 95.0,  0.060, 80.0),  # hypoxaemia
    ("FiO2",            "hi", 0.40,  1.20, 1.00),   # supplemental O2 / ventilation
    # --- perfusion / acid-base ---
    ("Lactate",         "hi", 1.8,   0.30, 8.0),
    ("pH",              "lo", 7.35,  2.50, 7.00),
    ("HCO3",            "lo", 22.0,  0.040, 10.0),
    ("BaseExcess",      "lo", -2.0,  0.030, -15.0),
    # --- inflammation / haematology ---
    ("WBC",             "hi", 11.0,  0.055, 30.0),  # leukocytosis
    ("WBC",             "lo", 4.0,   0.20, 0.5),    # leukopenia
    ("Platelets",       "lo", 150.0, 0.006, 20.0),  # SOFA coagulation
    ("PTT",             "hi", 36.0,  0.008, 100.0),
    ("Fibrinogen",      "lo", 200.0, 0.002, 80.0),
    ("Hct",             "lo", 30.0,  0.030, 18.0),
    # --- organ dysfunction (SOFA renal / liver) ---
    ("Creatinine",      "hi", 1.2,   0.25, 4.5),
    ("BUN",             "hi", 20.0,  0.012, 90.0),
    ("Bilirubin_total", "hi", 1.2,   0.18, 8.0),
    ("AST",             "hi", 40.0,  0.0015, 400.0),
    # --- metabolic ---
    ("Glucose",         "hi", 140.0, 0.002, 350.0),
    ("Calcium",         "lo", 8.2,   0.15, 6.0),
    ("Chloride",        "hi", 108.0, 0.025, 125.0),
    ("Phosphate",       "hi", 4.5,   0.08, 9.0),
]

# Linear terms on raw values (log-odds per unit).
LINEAR = {
    "Age": 0.006,      # older patients slightly higher risk
    "Gender": 0.08,    # male slightly higher
    "Unit1": 0.05,     # medical ICU
}

# "<lab> drawn this hour": weight on the *_missing indicator is negative, so a fresh
# measurement (indicator 0) raises the score relative to no measurement.
DRAWN_BONUS = {
    "Lactate": 0.25,   # lactate is drawn when sepsis / shock is suspected
    "WBC": 0.08,
    "Temp": 0.05,
    "BUN": 0.04,
    "pH": 0.05,
    "Fibrinogen": 0.05,
}

INTERCEPT = -5.6


def build(features, classes):
    f = {name: i for i, name in enumerate(features)}
    nF = len(features)
    k_pos = classes.index("sepsis")

    W0 = np.zeros((2, nF))
    b = np.zeros(2)
    b[k_pos] = INTERCEPT

    rows_w1, rows_b1, w2 = [], [], []

    def hinge(var, sign, threshold, out_w):
        """unit = relu(sign * (x[var] - threshold)), contributes out_w * unit."""
        w = np.zeros(nF)
        w[f[var]] = sign
        rows_w1.append(w)
        rows_b1.append(-sign * threshold)
        w2.append(out_w)

    for var, d, t, s, cap in HINGES:
        if d == "hi":
            hinge(var, +1.0, t, s)
            hinge(var, +1.0, cap, -s)      # flatten above cap
        else:
            hinge(var, -1.0, t, s)
            hinge(var, -1.0, cap, -s)      # flatten below cap

    # ICU length of stay: steep rise over the first ~10 h, then slower, flat after 1 week.
    W0[k_pos, f["ICULOS"]] = 0.10
    hinge("ICULOS", +1.0, 10.0, -0.075)    # slope 0.025/h for 10..50 h
    hinge("ICULOS", +1.0, 50.0, -0.020)    # slope 0.005/h for 50..170 h
    hinge("ICULOS", +1.0, 170.0, -0.005)   # flat after 170 h

    # Time in hospital before ICU admission (negative HospAdmTime): longer prior stay
    # (ward deterioration, hospital-acquired infection) -> higher risk, capped at 72 h.
    hinge("HospAdmTime", -1.0, 0.0, 0.006)
    hinge("HospAdmTime", -1.0, -72.0, -0.006)

    for var, w in LINEAR.items():
        W0[k_pos, f[var]] += w
    for var, w in DRAWN_BONUS.items():
        W0[k_pos, f[var + "_missing"]] -= w
        b[k_pos] += w   # keep the overall level unchanged when not drawn

    H = len(rows_w1)
    assert H <= 64, H
    W1 = np.array(rows_w1)
    b1 = np.array(rows_b1)
    W2 = np.zeros((2, H))
    W2[k_pos] = np.array(w2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
