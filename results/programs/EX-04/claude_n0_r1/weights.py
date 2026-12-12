import numpy as np

# Hand-set coefficients, in mL/kg/min per standard deviation of each (standardized) input.
# Rationale (see FINAL.md):
#   age      ~ -0.25 mL/kg/min per year, SD ~11 y           -> -2.5
#   sex_code minority code (~14%) = female; ~-5 mL/kg/min after
#            body size is accounted for; SD of 0/1 code ~0.35 -> -1.8
#   weight   heavier at the same height = more fat mass, VO2 is per kg -> -3.0
#   height   taller at the same weight = leaner                        -> +1.5
#   HR       higher heart rate at the same submaximal work = lower fitness
#   speed    more external work at the same heart rate = higher fitness
LINEAR = {
    "age_years": -2.5,
    "sex_code": -1.8,
    "weight_kg": -3.0,
    "height_cm": 1.5,
    "hr_mean": -1.0,
    "hr_sd": 0.0,
    "hr_start_30sec": -0.4,
    "hr_final_30sec": -2.0,
    "hr_slope_per_min": 0.0,
    "speed_mean_kmh": 0.5,
    "speed_final_kmh": 1.5,
    "speed_slope_kmh_per_min": 0.3,
}

INTERCEPT = 45.0  # puts the median-input prediction (~46.8) near the participant-weighted median 46.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)

    W0 = np.zeros((1, n))
    for name, w in LINEAR.items():
        W0[0, idx[name]] = w
    b = np.array([INTERCEPT])

    # Hidden units: soften the linear extrapolation in long, heavy tails so a few
    # unusual protocol / body-size values cannot drive absurd predictions.
    H = 4
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    # 1) speed_final far below typical (slow protocol): cap extra penalty beyond -2 SD
    W1[0, idx["speed_final_kmh"]] = -1.0
    b1[0] = -2.0
    W2[0, 0] = 1.0          # slope 1.5 -> 0.5 beyond -2 SD
    # 2) speed_slope far below typical: cancel its linear effect beyond -2 SD
    W1[1, idx["speed_slope_kmh_per_min"]] = -1.0
    b1[1] = -2.0
    W2[0, 1] = 0.3
    # 3) very heavy participants: soften the weight penalty beyond +2 SD
    W1[2, idx["weight_kg"]] = 1.0
    b1[2] = -2.0
    W2[0, 2] = 1.0          # slope -3 -> -2 beyond +2 SD
    # 4) age beyond ~+1.5 SD (late 40s and older): slightly steeper decline
    W1[3, idx["age_years"]] = 1.0
    b1[3] = -1.5
    W2[0, 3] = -0.8

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
