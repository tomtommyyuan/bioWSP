"""Hand-written blood methylation clock; no training or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    # Give the strongest marker most of the weight, with smaller votes
    # from independent age-associated loci. Each single-site age rule
    # maps its supplied beta range to approximately 10--84 years.
    components = [
        (0.50, -60.0, {'cg16867657': 180.0}),
        (0.05, -8.0, {'cg24724428': 205.0}),
        (0.05, -89.0, {'cg21572722': 310.0}),
        (0.10, -50.0, {'cg06639320': 200.0}),
        (0.15, -29.0, {'cg22454769': 150.0}),
        (0.10, -22.0, {'cg07553761': 225.0}),
        (0.05, -18.0, {'cg14361627': 280.0}),
    ]
    bias = 0.0
    for share, intercept, coefficients in components:
        bias += share * intercept
        for name, coefficient in coefficients.items():
            w0[0, idx[name]] += share * coefficient
    # Correct mild age-related saturation using the combined estimate.
    # Above 60 years, expand the remaining age difference by 40%.
    # This maps a base estimate of 84 to 93.6, near the stated upper age.
    # Three ReLU hinges also bound the result to the stated age range.
    upper_knot = 60.0 + (94.0 - 60.0) / 1.40
    w1 = np.concatenate([-w0, w0, w0], axis=0)
    return {
        'W0': w0,
        'b': np.array([bias], dtype=np.float64),
        'W1': w1,
        'b1': np.array([15.0 - bias, bias - 60.0, bias - upper_knot],
                       dtype=np.float64),
        'W2': np.array([[1.0, 0.40, -1.40]], dtype=np.float64),
    }
