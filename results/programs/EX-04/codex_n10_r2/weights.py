import numpy as np


def build(features, classes):
    """Hand-set physiological estimates; inputs are already standardized."""
    coefficients = {
        "age_years": -3.0,
        "sex_code": -2.0,
        "weight_kg": -5.0,
        "height_cm": 3.0,
        "hr_mean": -1.0,
        "hr_sd": 0.0,
        "hr_start_30sec": 0.0,
        "hr_final_30sec": -0.5,
        "hr_slope_per_min": 0.0,
        "speed_mean_kmh": 1.0,
        "speed_final_kmh": 0.5,
        "speed_slope_kmh_per_min": 0.0,
    }
    return {
        "W0": np.array([[coefficients[f] for f in features]], dtype=float),
        "b": np.array([47.5], dtype=float),
    }
