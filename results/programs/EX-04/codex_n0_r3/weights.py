"""Hand-set physiology prior; no training, calibration, or data access."""

import numpy as np


def build(features, classes):
    """Return a bounded, piecewise-linear prediction in mL/kg/min."""
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 12 or len(idx) != 12:
        raise ValueError("Expected the 12 distinct early-exercise features")

    # Coefficients are output-unit changes per standardized input unit.
    # Correlated speed and HR measurements share one effect budget each.
    coefficients = {
        "age_years": -3.0,
        "sex_code": 0.0,  # The numeric sex-to-category mapping is unspecified.
        "weight_kg": -2.0,
        "height_cm": 1.3,
        "hr_mean": -2.4,
        "hr_sd": 0.0,
        "hr_start_30sec": 0.0,
        "hr_final_30sec": -3.6,
        "hr_slope_per_min": 0.0,
        "speed_mean_kmh": 2.475,
        "speed_final_kmh": 3.025,
        "speed_slope_kmh_per_min": 0.0,
    }
    w = np.zeros(len(features), dtype=np.float64)
    for name, coefficient in coefficients.items():
        w[idx[name]] = coefficient

    baseline = 46.5  # Supplied participant-weighted median, in mL/kg/min.

    # Let q = baseline + w @ x. Keep q unchanged from 30 to 65;
    # halve its slope outside that interval, then cap at 18 and 80.
    # These broad, hand-chosen shoulders limit unsupported extrapolation.
    lower_shoulder, upper_shoulder = 30.0, 65.0
    lower_limit, upper_limit = 18.0, 80.0
    lower_flat = 2.0 * lower_limit - lower_shoulder
    upper_flat = 2.0 * upper_limit - upper_shoulder

    return {
        "W0": w.reshape(1, -1),
        "b": np.array([baseline], dtype=np.float64),
        "W1": np.stack((-w, w, -w, w)),
        "b1": np.array(
            [
                lower_shoulder - baseline,
                baseline - upper_shoulder,
                lower_flat - baseline,
                baseline - upper_flat,
            ],
            dtype=np.float64,
        ),
        "W2": np.array([[0.5, -0.5, 0.5, -0.5]], dtype=np.float64),
    }
