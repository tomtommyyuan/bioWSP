"""Hand-specified steatosis score; no training, data access, or fitted values."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -0.65
    hidden, offsets, outgoing = [], [], []

    def term(coefficients, bias, weight):
        row = np.zeros(n, dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(float(bias))
        outgoing.append(float(weight))

    def curve(coefficients, knots, values, shift=0.0, scale=1.0):
        """Continuous piecewise linear curve, constant beyond both endpoints."""
        nonlocal intercept
        values = [scale * value for value in values]
        intercept += values[0]
        slopes = np.diff(values) / np.diff(knots)
        previous = 0.0
        for k, knot in enumerate(knots):
            following = float(slopes[k]) if k < len(slopes) else 0.0
            difference = following - previous
            if abs(difference) > 1e-12:
                term(coefficients, shift - knot, difference)
            previous = following

    def log_curve(name, knots, reference, coefficient):
        curve({name: 1.0}, knots,
              [coefficient * np.log(k / reference) for k in knots])

    # Overall adiposity and central adiposity contribute independently, with
    # diminishing increments in extreme obesity. Height partly adjusts waist
    # for body frame and for the inclusion of adolescents.
    curve({'BMI': 1.0},
          [16, 22, 27, 32, 40, 50, 65],
          [-1.45, -0.75, 0.0, 0.70, 1.55, 2.05, 2.50], scale=0.75)
    curve({'waist_circumference': 1.0, 'height': -0.25},
          [55, 75, 95, 110, 130, 155, 185],
          [-1.90, -0.95, 0.0, 0.72, 1.45, 2.00, 2.25], shift=41.25, scale=0.75)
    curve({'age': 1.0}, [12, 18, 35, 50, 65, 80],
          [-0.75, -0.50, -0.17, 0.10, 0.25, 0.18])

    # Log-like enzyme curves limit the influence of hepatitis, cholestasis,
    # muscle injury and other causes of extreme values. ALT relative to AST
    # is more characteristic of steatosis than AST alone.
    log_curve('ALT', [6, 12, 20, 35, 60, 100], 20, 1.35)
    log_curve('AST', [8, 15, 25, 45, 90], 20, -0.80)
    log_curve('GGT', [6, 12, 22, 45, 90, 180], 20, 0.30)
    log_curve('triglycerides', [30, 60, 100, 170, 300, 600], 100, 0.50)

    # Glycemia is a separate metabolic signal. Missing HbA1c and fasting
    # glucose receive exactly neutral contributions at their supplied fills.
    linear[idx['told_diabetes']] = 0.45
    linear[idx['told_borderline_diabetes']] = 0.20
    curve({'HbA1c': 1.0}, [4.5, 5.4, 5.7, 6.5, 8.5],
          [-0.10, 0.0, 0.15, 0.45, 0.65])
    curve({'serum_glucose': 1.0}, [75, 95, 140, 220],
          [-0.08, 0.0, 0.18, 0.34])
    curve({'fasting_glucose': 1.0}, [95, 110, 160],
          [0.0, 0.06, 0.16])
    curve({'uric_acid': 1.0, 'male': -1.0}, [2.5, 5, 8.5],
          [-0.25, 0.0, 0.35])
    curve({'WBC': 1.0}, [3, 7, 12], [-0.12, 0.0, 0.15])

    assert len(hidden) <= 64
    positive = classes.index('cap_274_or_more')
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W0[positive] = linear
    b[positive] = intercept
    W2[positive] = outgoing
    return {'W0': W0, 'b': b, 'W1': np.array(hidden),
            'b1': np.array(offsets), 'W2': W2}
