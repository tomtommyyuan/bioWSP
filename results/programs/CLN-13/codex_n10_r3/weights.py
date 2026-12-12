"""Hand-written volume-deficit model; coefficients and output are in mL."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    coefficients = {
        'age_years': -40.0, 'sex_code': -8.0, 'height_cm': 5.0,
        'baseline_fev1_ml': -160.0, 'baseline_fvc_ml': 160.0,
        'baseline_fef25_75_ml_s': -5.0, 'wheeze_past_year': 15.0,
        'ever_100_cigarettes': -5.0,
        'missing__ever_100_cigarettes': 3.65,
    }
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    for name, value in coefficients.items():
        w0[0, idx[name]] = value
    return {'W0': w0, 'b': np.array([160.0], dtype=np.float64)}
