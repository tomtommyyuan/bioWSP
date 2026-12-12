import numpy as np

# Hand-set linear model (no fitting). Units: mL/kg/min per 1 SD of each standardized input.
COEF = {
    "age_years": -2.5,
    "sex_code": -3.2,
    "weight_kg": -4.5,
    "height_cm": 2.7,
    "hr_final_30sec": -1.5,
    "hr_mean": -0.5,
}
BIAS = 46.5


def build(features, classes):
    W0 = np.array([[COEF.get(f, 0.0) for f in features]], dtype=float)
    b = np.array([BIAS], dtype=float)
    return {"W0": W0, "b": b}
