"""Hand-set physiology prior for peak VO2, in mL/kg/min.

All coefficients act on standardized inputs. No fitting or data access occurs.
"""

import numpy as np


def build(features, classes):
    """Return a bounded linear predictor in the requested residual-ReLU form."""
    coefficients = {
        "age_years": -3.0,
        "sex_code": 0.0,  # The direction of this categorical code is unspecified.
        "weight_kg": -3.0,
        "height_cm": 1.5,
        "hr_mean": -1.5,
        "hr_sd": 0.0,
        "hr_start_30sec": 0.0,
        "hr_final_30sec": -3.5,
        "hr_slope_per_min": 0.0,
        "speed_mean_kmh": 3.5,
        "speed_final_kmh": 3.0,
        "speed_slope_kmh_per_min": 0.0,
    }
    if len(features) != len(coefficients) or set(features) != set(coefficients):
        raise ValueError("Expected the twelve named early-exercise features")

    w = np.array([coefficients[name] for name in features], dtype=np.float64)
    center = 46.5
    lower = 15.0
    upper = 85.0

    # If s = center + w @ x, these two units give
    # s + relu(lower - s) - relu(s - upper) = clip(s, lower, upper).
    return {
        "W0": w.reshape(1, -1),
        "b": np.array([center], dtype=np.float64),
        "W1": np.stack((-w, w)),
        "b1": np.array([lower - center, center - upper], dtype=np.float64),
        "W2": np.array([[1.0, -1.0]], dtype=np.float64),
    }
