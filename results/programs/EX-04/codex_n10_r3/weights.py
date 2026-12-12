import numpy as np


def build(features, classes):
    """Return fixed physiological rules in the prescribed affine/ReLU format.

    All coefficients and thresholds are hand-written. Inputs are already
    standardized; the output is peak VO2 in mL/kg/min. No data are accessed.
    """
    coefficients = {
        "age_years": -4.5,
        "sex_code": -3.0,  # Assumes the higher code denotes female sex.
        "weight_kg": -3.5,
        "height_cm": 2.0,
        "hr_mean": -1.0,
        "hr_sd": 0.0,
        "hr_start_30sec": 0.0,
        "hr_final_30sec": -0.5,
        "hr_slope_per_min": 0.0,
        "speed_mean_kmh": 1.0,
        "speed_final_kmh": 0.0,
        "speed_slope_kmh_per_min": 0.0,
    }
    idx = {name: i for i, name in enumerate(features)}
    hidden = []
    hidden_bias = []
    output = []

    def hinge(terms, bias, scale):
        row = np.zeros(len(features), dtype=float)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        hidden_bias.append(bias)
        output.append(scale)

    # Benefits of youth and low mass relative to stature eventually plateau.
    hinge({"age_years": -1.0}, -1.0, -4.5)
    hinge({"weight_kg": -1.0, "height_cm": 2.0 / 3.5}, -1.0, -3.5)
    # Limit the influence of noisy HR and unusual starting protocols.
    hinge({"hr_mean": 2.0 / 3.0, "hr_final_30sec": 1.0 / 3.0}, -1.5, 1.5)
    hinge({"hr_mean": -2.0 / 3.0, "hr_final_30sec": -1.0 / 3.0}, -1.5, -1.5)
    hinge({"speed_mean_kmh": 1.0}, -1.5, -1.0)
    hinge({"speed_mean_kmh": -1.0}, -1.5, 1.0)
    return {
        "W0": np.array([[coefficients[name] for name in features]], dtype=float),
        "b": np.array([46.5], dtype=float),
        "W1": np.array(hidden, dtype=float),
        "b1": np.array(hidden_bias, dtype=float),
        "W2": np.array([output], dtype=float),
    }
