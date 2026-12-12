import numpy as np


def build(features, classes):
    """Return deterministic, hand-written weights predicting FEV1 change in mL.

    Inputs are already standardized. No data, fitting, files, or processes
    are used here. The class argument is unused for this regression task.
    """
    # Absolute response depends on lung size, baseline airflow limitation,
    # and the likelihood that the limitation is reversible. All coefficients
    # are manually specified in mL per standardized input unit.
    coefficients = {
        "age_years": -85.0,
        "sex_code": -15.0,
        "height_cm": 20.0,
        "baseline_fev1_ml": -35.0,
        "baseline_fvc_ml": 45.0,
        "baseline_pef_ml_s": -10.0,
        "baseline_fef25_75_ml_s": -5.0,
        "baseline_fev1_fvc": -5.0,
        "ever_100_cigarettes": 0.0,
        "current_smoker": 0.0,
        "wheeze_past_year": 10.0,
        "missing__ever_100_cigarettes": 0.0,
        "missing__current_smoker": 0.0,
    }
    idx = {name: i for i, name in enumerate(features)}
    hidden_weights = np.zeros((2, len(features)), dtype=float)
    # Soften the decline with age above +0.5 standardized age units.
    hidden_weights[0, idx["age_years"]] = 1.0
    # Additional response for the combination of younger age and obstruction.
    hidden_weights[1, idx["age_years"]] = -1.0
    hidden_weights[1, idx["baseline_fev1_fvc"]] = -1.0
    return {
        "W0": np.array([[coefficients[f] for f in features]], dtype=float),
        "b": np.array([145.0], dtype=float),
        "W1": hidden_weights,
        "b1": np.array([-0.5, -0.5], dtype=float),
        "W2": np.array([[45.0, 20.0]], dtype=float),
    }
