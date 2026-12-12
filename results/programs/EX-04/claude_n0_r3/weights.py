import numpy as np

# Hand-set model: predicted peak VO2 (mL/kg/min) from standardized early-window inputs.
# Coefficients are in mL/kg/min per training SD of each input (no fitting, prior knowledge only).

LINEAR = {
    "age_years": -2.0,               # ~ -0.2 to -0.3 mL/kg/min per year in adults
    "sex_code": -2.6,                # minority code (~14%, presumably female) ~7-8 mL/kg/min lower
    "weight_kg": -2.2,               # VO2 is per kg: extra mass (mostly fat) lowers it
    "height_cm": 0.6,                # at fixed weight, taller = leaner
    "hr_mean": -1.0,                 # higher HR at a given early workload = lower fitness
    "hr_sd": 0.0,
    "hr_start_30sec": -0.4,          # higher near-rest HR = less fit
    "hr_final_30sec": -1.2,          # HR reached at end of minute 4
    "hr_slope_per_min": -0.2,
    "speed_mean_kmh": 0.6,           # faster protocol / more external work = fitter
    "speed_final_kmh": 1.2,
    "speed_slope_kmh_per_min": 0.4,
}

BIAS = 45.8

# Hinge terms: (feature, knot in z units, slope beyond knot)
HINGES = [
    ("age_years", 1.5, -1.5),   # decline steepens in older (~40+) participants
    ("weight_kg", 1.5, -1.0),   # heavy participants lose extra per-kg VO2
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    for f, w in LINEAR.items():
        if f in idx:
            W0[0, idx[f]] = w
    H = len(HINGES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for h, (f, knot, slope) in enumerate(HINGES):
        if f in idx:
            W1[h, idx[f]] = 1.0
            b1[h] = -knot
            W2[0, h] = slope
    return {
        "W0": W0,
        "b": np.array([BIAS]),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
