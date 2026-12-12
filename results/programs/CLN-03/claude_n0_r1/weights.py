"""Hand-written in-hospital mortality score (PhysioNet/CinC 2012), no training.

Structure: a SAPS/APACHE-like additive risk score on the log-odds scale.
  * Bounded variables (age, GCS, ICU type, ventilation, missing flags) enter linearly via W0.
  * Every physiological/lab variable enters through a *clipped ramp*
        risk = total * (clip(x, lo, hi) - lo) / (hi - lo)      (high values bad)
        risk = total * (hi - clip(x, lo, hi)) / (hi - lo)      (low values bad)
    built from two ReLU units each.  Clipping makes the score robust to the
    unclean outliers in the challenge files (e.g. pH 735, urine 10000 mL)
    and gives zero risk inside the normal range.
All risk is put on logits[1]; logits[0] is 0, so score = logits[1].
"""
import numpy as np


# (feature, lo, hi, total log-odds at the abnormal end, direction)
#   direction +1: risk rises from lo to hi;  -1: risk rises as x falls from hi to lo
RAMPS = [
    # renal
    ("BUN_last",        15.0,  45.0, 0.85, +1),
    ("BUN_max",         45.0, 120.0, 0.35, +1),
    ("Creatinine_max",   1.3,   3.5, 0.15, +1),
    # perfusion / acid-base
    ("Lactate_last",     1.5,   8.0, 0.80, +1),
    ("Lactate_max",      2.0,  12.0, 0.40, +1),
    ("HCO3_min",        12.0,  22.0, 0.50, -1),
    ("pH_min",           7.00,  7.30, 0.35, -1),
    # liver
    ("Bilirubin_max",    1.2,   4.0, 0.30, +1),
    ("Bilirubin_last",   4.0,  20.0, 0.40, +1),
    ("AST_max",         60.0, 800.0, 0.25, +1),
    ("Albumin_min",      1.5,   3.3, 0.50, -1),
    # haematology
    ("Platelets_min",   20.0, 140.0, 0.50, -1),
    ("WBC_max",         12.0,  35.0, 0.35, +1),
    ("WBC_min",          1.0,   4.0, 0.35, -1),
    ("HCT_min",         20.0,  27.0, 0.15, -1),
    # haemodynamics
    ("HR_max",         100.0, 145.0, 0.30, +1),
    ("HR_last",         90.0, 130.0, 0.30, +1),
    ("SysABP_last",     80.0, 110.0, 0.30, -1),
    ("NISysABP_last",   80.0, 110.0, 0.30, -1),
    ("NISysABP_min",    65.0,  95.0, 0.25, -1),
    ("MAP_last",        55.0,  70.0, 0.20, -1),
    # respiratory
    ("RespRate_max",    22.0,  38.0, 0.30, +1),
    ("FiO2_last",        0.40,  1.00, 0.40, +1),
    ("PaO2_min",        50.0,  80.0, 0.25, -1),
    # temperature
    ("Temp_last",       34.5,  36.5, 0.30, -1),
    # electrolytes / glucose
    ("Na_max",         146.0, 158.0, 0.30, +1),
    ("Na_min",         124.0, 134.0, 0.15, -1),
    ("K_max",            5.3,   7.0, 0.15, +1),
    ("Glucose_min",     45.0,  70.0, 0.20, -1),
    # urine (per charted entry): oliguria
    ("Urine_max",       60.0, 300.0, 0.45, -1),
    ("Urine_last",       5.0,  50.0, 0.25, -1),
    # myocardial injury
    ("TroponinT_max",    0.05,  2.0, 0.35, +1),
]

LINEAR = {
    "Age": 0.030,              # ~SAPS II: +0.3 log-odds per decade
    "GCS_last": -0.130,        # strongest neuro predictor; 3 -> +1.56
    "GCS_min": -0.040,         # sedation-confounded, smaller weight
    "MechVent_max": 0.30,      # ventilated at any time in 48h
    "ICUType_CSRU": -0.70,     # post cardiac surgery: low mortality
    "ICUType_CCU": -0.10,
    "ICUType_MICU": 0.20,
    "ICUType_SICU": 0.00,
    "Urine_missing": 0.20,     # no urine charted: anuria / dialysis likely
    "GCS_missing": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    assert list(classes) == ["survivor", "in_hospital_death"]

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[1, idx[name]] = w

    H = 2 * len(RAMPS)
    assert H <= 64
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (name, lo, hi, total, d) in enumerate(RAMPS):
        j = idx[name]
        s = total / (hi - lo)
        u, v = 2 * k, 2 * k + 1
        if d > 0:
            # relu(x - lo) - relu(x - hi)
            W1[u, j], b1[u] = 1.0, -lo
            W1[v, j], b1[v] = 1.0, -hi
        else:
            # relu(hi - x) - relu(lo - x)
            W1[u, j], b1[u] = -1.0, hi
            W1[v, j], b1[v] = -1.0, lo
        W2[1, u] = s
        W2[1, v] = -s

    # Centre: typical survivor-ish patient (age ~65, GCS 15, a few mild
    # abnormalities ~0.8) should sit near the base rate logit (-1.8);
    # threshold shifted up a little so score > 0 flags high-risk stays.
    b[1] = -1.8 - 0.030 * 65 - 0.8 + (0.130 + 0.040) * 15 - 0.3

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
