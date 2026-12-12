"""Hand-written hourly sepsis early-warning score (no training).

Score = sum of clinically motivated piecewise-linear terms in log-odds units, each
term built from ReLU hinges on one charted variable:
    relu(x - t)  for "too high" risk,   relu(t - x)  for "too low" risk,
and a second hinge with opposite weight caps the effect so that charting outliers
cannot dominate. Measurement indicators (labs drawn this hour) enter linearly.
Only class 1 (sepsis) receives weight; class 0 stays at zero, so
score = logits[1] - logits[0] = the sum of the terms.
"""
import numpy as np

# (variable, direction, threshold, weight per unit, cap threshold or None)
# direction +1: weight * relu(x - t) ; direction -1: weight * relu(t - x)
# cap: the effect stops growing beyond the cap value of x.
HINGES = [
    # time in ICU: risk of a labelled hour rises with length of stay (strong in this data)
    ("ICULOS", +1, 0.0, 0.052, None),
    ("ICULOS", +1, 24.0, -0.0325, None),
    ("ICULOS", +1, 72.0, -0.013, None),
    # SIRS / qSOFA style vital signs
    ("HR", +1, 85.0, 0.025, 160.0),
    ("HR", +1, 110.0, 0.010, 160.0),
    ("Temp", +1, 37.3, 1.00, 41.0),
    ("Temp", -1, 36.0, 0.40, 33.0),
    ("Resp", +1, 18.0, 0.090, 40.0),
    ("MAP", -1, 70.0, 0.040, 40.0),
    ("SBP", -1, 100.0, 0.010, 60.0),
    ("O2Sat", -1, 95.0, 0.050, 80.0),
    ("FiO2", +1, 0.21, 3.50, 1.0),
    # labs: inflammation, perfusion and SOFA organ dysfunction
    ("WBC", +1, 12.0, 0.040, 40.0),
    ("WBC", -1, 4.0, 0.150, 0.0),
    ("Lactate", +1, 1.5, 0.250, 10.0),
    ("Platelets", -1, 150.0, 0.004, 0.0),
    ("Bilirubin_total", +1, 1.2, 0.100, 10.0),
    ("Creatinine", +1, 1.2, 0.200, 5.0),
    ("BUN", +1, 20.0, 0.010, 100.0),
    ("pH", -1, 7.35, 2.0, 7.0),
    ("HCO3", -1, 22.0, 0.050, 10.0),
    ("BaseExcess", -1, -2.0, 0.050, -15.0),
    ("PTT", +1, 35.0, 0.010, 100.0),
    ("Glucose", +1, 140.0, 0.002, 400.0),
    ("Hgb", -1, 10.0, 0.050, 6.0),
    # demographics / admission
    ("Age", +1, 40.0, 0.008, 100.0),
    ("HospAdmTime", -1, 0.0, 0.010, -48.0),
]

# linear terms on raw inputs (log-odds per unit)
LINEAR = {
    "Gender": 0.10,
    # a lab drawn this hour (indicator = 0) signals an active work-up
    "Lactate_missing": -0.30,
    "WBC_missing": -0.10,
    "Temp_missing": -0.10,
}

LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
        "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
LAB_DRAWN = 0.0
LAB_SCALE = 0.6 # common multiplier of the laboratory hinge weights above

BIAS = -4.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    k1 = classes.index("sepsis")

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    b[k1] = BIAS
    for name, w in LINEAR.items():
        W0[k1, idx[name]] += w
    # number of laboratory tests drawn this hour (each lab indicator = 0 when drawn)
    for name in LABS:
        W0[k1, idx[name + "_missing"]] -= LAB_DRAWN
        b[k1] += LAB_DRAWN  # keeps the score of an hour without draws unchanged

    rows, b1s, w2s = [], [], []
    for name, d, t, w, cap in HINGES:
        if name in LABS and name != "FiO2":
            w = w * LAB_SCALE
        r = np.zeros(D)
        r[idx[name]] = d
        rows.append(r); b1s.append(-d * t); w2s.append(w)
        if cap is not None:
            r = np.zeros(D)
            r[idx[name]] = d
            rows.append(r); b1s.append(-d * cap); w2s.append(-w)
    H = len(rows)
    assert H <= 64, H
    W1 = np.array(rows)
    b1 = np.array(b1s)
    W2 = np.zeros((2, H))
    W2[k1] = np.array(w2s)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
