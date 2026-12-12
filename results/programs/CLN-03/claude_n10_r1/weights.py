"""Hand-written in-hospital mortality score (PhysioNet/CinC 2012), no training.

Score = logit[1] - logit[0]; logit[0] is held at 0, so all weights go into class 1.

Structure (SAPS/APACHE-like, written as log-odds points):
  * linear terms (W0) for well-bounded inputs: age, ICU type, mechanical ventilation, GCS;
  * hidden ReLU units (W1, b1, W2) for "distance beyond a normal threshold" of vitals and labs.
    Each derangement is relu(d * (x - t)) with weight w; when a cap is given, a second unit
    relu(d * (x - (t + d*cap))) with weight -w saturates the term so that charting outliers
    (e.g. wrong units, artefacts) cannot dominate the score.
"""
import numpy as np

# (feature, threshold, direction (+1: high is bad, -1: low is bad), log-odds per unit, cap or None)
DERANGEMENTS = [
    # renal
    ("BUN_last", 20.0, +1, 0.030, 80.0),
    ("Creatinine_last", 1.5, +1, 0.10, 4.0),
    # perfusion / acid-base
    ("Lactate_max", 2.0, +1, 0.12, 10.0),
    ("Lactate_last", 2.0, +1, 0.18, 8.0),
    ("HCO3_min", 21.0, -1, 0.05, None),
    ("pH_min", 7.32, -1, 2.5, 0.40),
    # circulation
    ("HR_max", 100.0, +1, 0.012, 80.0),
    ("HR_last", 95.0, +1, 0.012, 60.0),
    ("SysABP_last", 100.0, -1, 0.015, 60.0),
    ("NISysABP_last", 100.0, -1, 0.015, 60.0),
    # temperature
    ("Temp_min", 36.0, -1, 0.30, 3.0),
    # coagulation / liver
    ("Platelets_min", 120.0, -1, 0.007, None),
    ("Bilirubin_max", 1.2, +1, 0.10, 10.0),
    ("AST_max", 80.0, +1, 0.0015, 600.0),
    ("Albumin_min", 3.2, -1, 0.45, None),
    # renal output (largest single charted urine entry: low = oliguria)
    ("Urine_max", 500.0, -1, 0.005, None),
    # inflammation
    ("WBC_max", 12.0, +1, 0.03, 30.0),
    ("WBC_min", 4.0, -1, 0.15, None),
    # electrolytes
    ("Na_last", 145.0, +1, 0.08, 15.0),
    ("Na_min", 133.0, -1, 0.03, 20.0),
    ("K_max", 5.5, +1, 0.25, 2.5),
    # respiratory
    ("FiO2_last", 0.45, +1, 1.5, 0.55),
    ("PaO2_min", 70.0, -1, 0.008, 40.0),
    ("SaO2_min", 90.0, -1, 0.025, 20.0),
    ("RespRate_max", 28.0, +1, 0.025, 25.0),
    # cardiac injury
    ("TroponinT_max", 0.1, +1, 0.30, 3.0),
    # haematology / metabolic
    ("HCT_min", 27.0, -1, 0.03, None),
    ("Glucose_max", 200.0, +1, 0.002, 300.0),
    ("Glucose_min", 70.0, -1, 0.02, None),
]

LINEAR = {
    "Age": 0.05,
    "ICUType_CSRU": -0.8,
    "ICUType_CCU": -0.3,
    "ICUType_SICU": -0.1,
    "ICUType_MICU": 0.0,
    "MechVent_missing": -0.35,  # never ventilated -> lower risk
    "GCS_min": -0.03,
}
BIAS = -0.05 * 65 - 3.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    death = classes.index("in_hospital_death")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[death, idx[f]] += w
    b[death] = BIAS

    rows, biases, outs = [], [], []

    def add(row, bias, w):
        rows.append(row)
        biases.append(bias)
        outs.append(w)

    # GCS deficit at 48 h; discounted in cardiac-surgery patients, whose low GCS is mostly
    # post-operative sedation rather than brain injury.
    r = np.zeros(n)
    r[idx["GCS_last"]] = -1.0
    r[idx["ICUType_CSRU"]] = -5.0
    add(r, 15.0, 0.24)

    for f, t, d, w, cap in DERANGEMENTS:
        r = np.zeros(n)
        r[idx[f]] = d
        add(r, -d * t, w)
        if cap is not None:
            r2 = np.zeros(n)
            r2[idx[f]] = d
            add(r2, -d * (t + d * cap), -w)

    H = len(rows)
    assert 1 <= H <= 64, H
    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.zeros((2, H))
    W2[death] = np.array(outs)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
