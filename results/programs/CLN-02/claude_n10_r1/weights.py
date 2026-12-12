"""Hand-written hourly sepsis early-warning score (no training).

The score is an additive sum of log-odds contributions. Each contribution is a
piecewise-linear function of one variable, built from ReLU hinge units placed
at clinical thresholds (SIRS / qSOFA / SOFA cut-offs). Hinges are placed at or
beyond the "normal value" used before a variable's first record, so a variable
that was never measured contributes nothing.
"""
import numpy as np

# Global multiplier on the hidden (physiology) part, relative to time/admin terms.
PHYS = 1.0

# (variable, threshold, direction, slope_in_logodds_per_unit, cap_or_None)
#   direction +1: contributes slope * (x - threshold) for x > threshold
#   direction -1: contributes slope * (threshold - x) for x < threshold
#   cap: value beyond which the contribution stops growing
HINGES = [
    # --- vital signs (SIRS / qSOFA) ---
    ("HR", 90.0, +1, 0.020, 140.0),
    ("Temp", 37.3, +1, 0.80, 40.0),
    ("Temp", 36.2, -1, 0.50, 34.0),
    ("Resp", 20.0, +1, 0.060, 40.0),
    ("MAP", 70.0, -1, 0.030, 40.0),
    ("SBP", 100.0, -1, 0.012, 60.0),
    ("O2Sat", 95.0, -1, 0.060, 80.0),
    # --- respiratory support / gas exchange ---
    ("FiO2", 0.25, +1, 0.40, 1.0),
    ("pH", 7.35, -1, 2.0, 7.0),
    ("HCO3", 22.0, -1, 0.04, 10.0),
    ("BaseExcess", -2.0, -1, 0.04, -15.0),
    # --- infection / inflammation ---
    ("WBC", 12.0, +1, 0.035, 30.0),
    ("WBC", 4.0, -1, 0.12, 0.5),
    ("Lactate", 1.5, +1, 0.25, 6.0),
    # --- organ dysfunction (SOFA) ---
    ("Creatinine", 1.2, +1, 0.18, 5.0),
    ("BUN", 20.0, +1, 0.012, 80.0),
    ("Bilirubin_total", 1.2, +1, 0.10, 8.0),
    ("Platelets", 150.0, -1, 0.004, 20.0),
    ("PTT", 40.0, +1, 0.008, 100.0),
    ("Fibrinogen", 200.0, -1, 0.003, 80.0),
    ("Bilirubin_direct", 0.4, +1, 0.10, 6.0),
    ("AST", 40.0, +1, 0.002, 300.0),
    ("Calcium", 8.0, -1, 0.20, 6.0),
    ("Glucose", 180.0, +1, 0.002, 350.0),
    # --- demographics / admin ---
    ("Age", 45.0, +1, 0.006, 90.0),
    ("HospAdmTime", 0.0, -1, 0.006, -200.0),
]

# Hours in the ICU: per-hour positive rate climbs steeply with length of stay
# (septic patients stay longer and labels persist after onset).
# Piecewise-linear slopes (log-odds per hour) on successive ICULOS segments.
ICULOS_KNOTS = [0.0, 24.0, 72.0, 200.0]
ICULOS_SLOPES = [0.030, 0.030, 0.026, 0.020]

# Linear terms on raw features / missing indicators (log-odds).
LINEAR = {
    # a lab drawn this hour (indicator 0) suggests clinical concern
    "Lactate_missing": -0.30,
    "WBC_missing": -0.10,
    "Temp_missing": -0.05,
    "Gender": 0.05,
    "Unit1": 0.15,
}

BIAS = -4.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("sepsis")
    neg = classes.index("no_sepsis")

    W1_rows, b1_list, w2_list = [], [], []

    def unit(var, s, t, w):
        # w * relu(s * (x - t))
        row = np.zeros(D)
        row[idx[var]] = s
        W1_rows.append(row)
        b1_list.append(-s * t)
        w2_list.append(w)

    for var, t, d, slope, cap in HINGES:
        unit(var, d, t, PHYS * slope)
        if cap is not None:
            unit(var, d, cap, -PHYS * slope)

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    # ICULOS: linear first segment (ICULOS >= 1 always) then slope changes.
    W0[pos, idx["ICULOS"]] += ICULOS_SLOPES[0]
    for k in range(1, len(ICULOS_KNOTS)):
        unit("ICULOS", 1.0, ICULOS_KNOTS[k], ICULOS_SLOPES[k] - ICULOS_SLOPES[k - 1])

    for name, w in LINEAR.items():
        W0[pos, idx[name]] += w
    b[pos] = BIAS

    W1 = np.array(W1_rows)
    b1 = np.array(b1_list)
    W2 = np.zeros((2, len(w2_list)))
    W2[pos] = np.array(w2_list)
    assert W1.shape[0] <= 64
    _ = neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
