import numpy as np

# Hand-set severity score (SAPS/APACHE-like) for in-hospital mortality.
# Linear terms go in W0; non-linear "points" are saturating ramps built from two ReLU
# hidden units each: w * clip((x - x0) / (x1 - x0), 0, 1). Saturation also limits the
# effect of recording outliers.

# (feature, x0 = value with 0 points, x1 = value with full points, points on the logit)
RAMPS = [
    # renal
    ("BUN_max", 18.0, 50.0, 0.70),
    ("BUN_max", 50.0, 110.0, 0.35),
    ("Urine_max", 350.0, 60.0, 0.80),
    ("Urine_last", 60.0, 5.0, 0.25),
    # metabolic / perfusion
    ("Lactate_max", 2.0, 8.0, 0.45),
    ("Lactate_last", 1.8, 6.0, 0.60),
    ("HCO3_min", 21.0, 12.0, 0.55),
    ("pH_min", 7.30, 7.05, 0.40),
    # liver / haem
    ("Bilirubin_max", 1.5, 10.0, 0.60),
    ("AST_max", 120.0, 1500.0, 0.30),
    ("Albumin_min", 3.0, 1.8, 0.45),
    ("Platelets_min", 140.0, 25.0, 0.50),
    ("WBC_max", 13.0, 35.0, 0.40),
    ("WBC_min", 3.5, 1.0, 0.30),
    ("HCT_min", 26.0, 20.0, 0.15),
    # haemodynamics / vitals
    ("HR_max", 105.0, 145.0, 0.40),
    ("SysABP_last", 105.0, 75.0, 0.35),
    ("NISysABP_last", 105.0, 75.0, 0.35),
    ("NISysABP_min", 90.0, 60.0, 0.15),
    ("Temp_min", 36.0, 34.5, 0.35),
    ("Temp_max", 38.3, 39.8, 0.10),
    ("RespRate_max", 26.0, 40.0, 0.25),
    ("FiO2_last", 0.40, 0.90, 0.40),
    ("PaO2_min", 75.0, 50.0, 0.20),
    # electrolytes / other
    ("Na_last", 145.0, 155.0, 0.35),
    ("Na_min", 133.0, 125.0, 0.15),
    ("K_max", 5.3, 6.5, 0.20),
    ("Glucose_min", 70.0, 45.0, 0.20),
    ("TroponinT_max", 0.1, 2.0, 0.30),
    ("GCS_last", 9.0, 3.0, 0.35),   # extra on top of the linear GCS term
    ("Weight_min", 60.0, 45.0, 0.20),
]

LINEAR = {
    "Age": 0.030,
    "GCS_last": -0.12,
    "GCS_min": -0.03,
    "ICUType_CSRU": -0.95,
    "ICUType_CCU": -0.10,
    "ICUType_MICU": 0.30,
    "ICUType_SICU": 0.0,
    "MechVent_max": 0.35,
    "Lactate_missing": -0.10,
    "Urine_missing": 0.20,
    "Gender": -0.05,
}

BIAS = -3.1 -0.030 * 65 + 0.12 * 15 + 0.03 * 15


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    death = classes.index("in_hospital_death")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[death, idx[name]] += w
    b[death] = BIAS

    H = 2 * len(RAMPS)
    assert H <= 64
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (name, x0, x1, w) in enumerate(RAMPS):
        j = idx[name]
        d = x1 - x0  # sign gives direction
        # h1 = relu((x - x0)/d), h2 = relu((x - x1)/d); h1 - h2 = clip((x-x0)/d, 0, 1)
        W1[2 * k, j] = 1.0 / d
        b1[2 * k] = -x0 / d
        W1[2 * k + 1, j] = 1.0 / d
        b1[2 * k + 1] = -x1 / d
        W2[death, 2 * k] = w
        W2[death, 2 * k + 1] = -w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
