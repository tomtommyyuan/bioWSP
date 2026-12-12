import numpy as np

# Hand-set coefficients, in mL/kg/min per training-SD of each standardized input.
# Rationale (see FINAL.md):
#   - older -> lower HRmax and age-related decline in mass-specific VO2max
#   - female, heavier for height (higher BMI / fat mass) -> lower mL/kg/min
#   - higher HR at low/early workload (start of window and end of minute 4)
#     -> larger fraction of HRmax already used, less trained heart -> less fit
#   - treadmill-speed inputs are left at 0: in this early window they mostly
#     reflect the protocol, and dev checks with either sign made things worse.
COEF = {
    "age_years": -2.0,
    "sex_code": -1.4,          # + = female (minority code, ~14 %)
    "weight_kg": -1.5,
    "height_cm": 0.8,
    "hr_mean": 0.0,
    "hr_sd": 0.0,
    "hr_start_30sec": -1.0,
    "hr_final_30sec": -1.5,
    "hr_slope_per_min": 0.0,
    "speed_mean_kmh": 0.0,
    "speed_final_kmh": 0.0,
    "speed_slope_kmh_per_min": 0.0,
}

# Floors (in z units) below which a feature stops pushing the prediction further:
# implemented as a*x + a*relu(floor - x) = a*max(x, floor).
FLOORS = {
}
# Ceilings: a*x - a*relu(x - ceil) = a*min(x, ceil)
CEILS = {
    "hr_final_30sec": 2.5,
}

INTERCEPT = 47.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    for f, c in COEF.items():
        W0[0, idx[f]] = c

    rows, b1, w2 = [], [], []
    for f, fl in FLOORS.items():
        r = np.zeros(n); r[idx[f]] = -1.0
        rows.append(r); b1.append(fl); w2.append(COEF[f])
    for f, ce in CEILS.items():
        r = np.zeros(n); r[idx[f]] = 1.0
        rows.append(r); b1.append(-ce); w2.append(-COEF[f])

    # centre intercept so the typical (training-median) participant gets INTERCEPT
    med = {"age_years": -0.21, "sex_code": -0.41, "weight_kg": -0.02, "height_cm": 0.01,
           "hr_mean": -0.07, "hr_sd": 0.02, "hr_start_30sec": -0.10, "hr_final_30sec": -0.06,
           "hr_slope_per_min": 0.05, "speed_mean_kmh": -0.13, "speed_final_kmh": 0.14,
           "speed_slope_kmh_per_min": 0.30}
    xm = np.array([med[f] for f in features])
    W1 = np.array(rows); b1 = np.array(b1, float); W2 = np.array([w2], float)
    pm = W0 @ xm + W2 @ np.maximum(W1 @ xm + b1, 0)
    b = np.array([INTERCEPT - pm[0]])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
