import numpy as np

# Hand-set linear model for peak VO2 (mL/kg/min) from standardized early-window inputs.
# Coefficients are in mL/kg/min per training standard deviation of each input.
COEF = {
    "age_years": -3.0,           # aerobic capacity falls ~0.3-0.5 mL/kg/min per year in adults
    "sex_code": -2.5,           # female (code 1, z~+2.45) ~7 mL/kg/min lower than male (z~-0.41)
    "weight_kg": -3.0,           # per-kg normalization: heavier people (more fat mass) score lower
    "height_cm": 1.0,           # at a given weight, taller = leaner (lower BMI)
    "hr_mean": -0.5,            # higher HR for the same work = less fit
    "hr_sd": 0.0,
    "hr_start_30sec": 0.0,
    "hr_final_30sec": -1.5,    # HR reached at end of minute 4: main cardiovascular-strain marker
    "hr_slope_per_min": -0.5,     # steeper HR climb = less reserve
    "speed_mean_kmh": 1.0,        # more external work in the same window = fitter
    "speed_final_kmh": 1.5,
    "speed_slope_kmh_per_min": 0.5,
}
INTERCEPT = 46.0


def build(features, classes):
    w = np.zeros((1, len(features)), dtype=float)
    for i, f in enumerate(features):
        w[0, i] = COEF.get(f, 0.0)
    return {"W0": w, "b": np.array([INTERCEPT], dtype=float)}
