import numpy as np


def build(features, classes):
    """Hand-set physiological predictor; no fitting or external resources."""
    # Effects are mL/kg/min per training standard deviation of the input.
    # Divide workload and heart-rate effects across correlated measurements
    # so that each measurement does not receive a full independent effect.
    effects = {
        "age_years": -3.4,
        "sex_code": 0.0,  # The numeric coding's meaning is unspecified.
        "weight_kg": -2.3,
        "height_cm": 1.2,
        "hr_mean": -2.8,
        "hr_sd": 0.0,  # Variability alone has no clear fitness direction.
        "hr_start_30sec": -0.8,
        "hr_final_30sec": -2.4,
        "hr_slope_per_min": -0.4,
        "speed_mean_kmh": 3.8,
        "speed_final_kmh": 4.2,
        "speed_slope_kmh_per_min": 0.4,
    }
    if len(features) != len(effects) or set(features) != set(effects):
        raise ValueError("Expected the twelve early-exercise features.")
    if list(classes) != ["vo2peak_ml_kg_min"]:
        raise ValueError("Expected the peak VO2 regression target.")

    linear = np.array([[effects[name] for name in features]], dtype=np.float64)
    baseline = 46.5  # Supplied participant-weighted training median.
    lower, upper = 15.0, 85.0

    # For raw = linear @ x + baseline, the two hidden units implement
    # raw + relu(lower - raw) - relu(raw - upper) = clip(raw, lower, upper).
    # Typical inputs retain all linear effects; extreme extrapolations stop
    # at broad bounds just outside the supplied training target range.
    return {
        "W0": linear,
        "b": np.array([baseline], dtype=np.float64),
        "W1": np.concatenate((-linear, linear), axis=0),
        "b1": np.array([lower - baseline, baseline - upper], dtype=np.float64),
        "W2": np.array([[1.0, -1.0]], dtype=np.float64),
    }
