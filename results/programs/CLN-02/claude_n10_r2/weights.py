import numpy as np

# Hand-set early-warning score for sepsis (no training).
# score = logits[1] - logits[0]; logits[0] is kept at 0 and everything goes into logits[1].
# Each hidden unit is a single-feature "hinge" relu(s * (x_f - t)), so the score is a sum of
# piecewise-linear, clinically motivated risk curves (SIRS / qSOFA / SOFA style derangements).

# (feature, direction, threshold, weight per unit beyond threshold)
#   direction +1: relu(x - t)   (risk when above t)
#   direction -1: relu(t - x)   (risk when below t)
# A negative-weight hinge at a further threshold caps (saturates) the preceding one.
HINGES = [
    # --- vital signs (SIRS / qSOFA) ---
    ("HR", +1, 85.0, 0.020), ("HR", +1, 140.0, -0.020),
    ("Temp", +1, 37.2, 0.60), ("Temp", +1, 39.5, -0.60),
    ("Temp", -1, 36.0, 0.40), ("Temp", -1, 34.0, -0.40),
    ("Resp", +1, 18.0, 0.050), ("Resp", +1, 36.0, -0.050),
    ("MAP", -1, 75.0, 0.030), ("MAP", -1, 45.0, -0.030),
    ("SBP", -1, 100.0, 0.015), ("SBP", -1, 70.0, -0.015),
    ("O2Sat", -1, 95.0, 0.050), ("O2Sat", -1, 80.0, -0.050),
    # --- respiratory support / gas exchange ---
    ("FiO2", +1, 0.21, 1.00), ("FiO2", +1, 1.00, -1.00),
    ("pH", -1, 7.35, 2.00), ("pH", -1, 7.00, -2.00),
    ("HCO3", -1, 22.0, 0.040), ("HCO3", -1, 10.0, -0.040),
    # --- inflammation / perfusion ---
    ("WBC", +1, 12.0, 0.040), ("WBC", +1, 30.0, -0.040),
    ("WBC", -1, 4.0, 0.100),
    ("Lactate", +1, 2.0, 0.250), ("Lactate", +1, 8.0, -0.250),
    # --- organ dysfunction (SOFA) ---
    ("Platelets", -1, 150.0, 0.004), ("Platelets", -1, 20.0, -0.004),
    ("Creatinine", +1, 1.2, 0.250), ("Creatinine", +1, 5.0, -0.250),
    ("BUN", +1, 20.0, 0.010), ("BUN", +1, 100.0, -0.010),
    ("Bilirubin_total", +1, 1.2, 0.150), ("Bilirubin_total", +1, 10.0, -0.150),
    ("PTT", +1, 40.0, 0.010), ("PTT", +1, 100.0, -0.010),
    ("Glucose", +1, 180.0, 0.002), ("Glucose", +1, 400.0, -0.002),
    ("Calcium", -1, 8.4, 0.20), ("Calcium", -1, 6.5, -0.20),
    ("Hct", -1, 32.0, 0.025), ("Hct", -1, 20.0, -0.025),
    ("Chloride", +1, 108.0, 0.02), ("Chloride", +1, 120.0, -0.02),
    # --- time in ICU / hospital (exposure to hospital-acquired infection) ---
    ("ICULOS", +1, 0.0, 0.040), ("ICULOS", +1, 24.0, -0.025),
    ("ICULOS", +1, 72.0, -0.012), ("ICULOS", +1, 300.0, -0.003),
    ("HospAdmTime", -1, 0.0, 0.003), ("HospAdmTime", -1, 150.0, -0.003),
]

# Linear terms on raw inputs (logit units per unit of x)
LINEAR = {
    "Age": 0.008,
    "Gender": 0.10,
    # a lab drawn this hour (indicator 0) suggests an active work-up -> slightly higher risk
    "Unit1": 0.15,
    "Lactate_missing": -0.30,
    "WBC_missing": -0.10,
    "Temp_missing": -0.05,
    # blood gas / work-up labs drawn this hour
    "pH_missing": -0.10,
    "BaseExcess_missing": -0.05,
    "PTT_missing": -0.05,
    "Bilirubin_total_missing": -0.05,
    "AST_missing": -0.05,
}

BIAS = -4.5


ONLY = None  # ablation switch; None = full model
TIME = {"ICULOS", "HospAdmTime"}
TIME_SCALE = 1.5
VITALS = {"HR", "Temp", "Resp", "MAP", "SBP", "O2Sat"}
VITAL_SCALE = 2.5


def build(features, classes):
    hinges, linear = list(HINGES), dict(LINEAR)  # local copies: build() is pure/repeatable
    if ONLY is not None:
        hinges = [h for h in hinges if h[0] in ONLY]
        linear = {k: w for k, w in linear.items() if k in ONLY}
    hinges = [(f, s, t, w * TIME_SCALE if f in TIME else w) for f, s, t, w in hinges]
    hinges = [(f, s, t, w * VITAL_SCALE if f in VITALS else w) for f, s, t, w in hinges]
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("sepsis")
    H = len(hinges)
    W0 = np.zeros((2, D))
    b = np.zeros(2)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(hinges):
        W1[h, idx[f]] = s
        b1[h] = -s * t
        W2[pos, h] = w
    for f, w in linear.items():
        W0[pos, idx[f]] = w
    b[pos] = BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
