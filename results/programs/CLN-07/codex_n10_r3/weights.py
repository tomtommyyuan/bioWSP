"""Handwritten fatty-liver score; no data access or parameter estimation."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('cap_274_or_more')
    width = len(features)
    linear = np.zeros(width, dtype=float)
    bias = float(np.log(0.3 / 0.7))
    hidden = []
    offsets = []
    output = []

    def hinge(name, knot, coefficient):
        row = np.zeros(width, dtype=float)
        row[idx[name]] = 1.0
        hidden.append(row)
        offsets.append(-float(knot))
        output.append(float(coefficient))

    def spline(name, knots, values):
        # Continuous linear interpolation, held constant outside the knots.
        nonlocal bias
        bias += float(values[0])
        previous = 0.0
        for k in range(len(knots) - 1):
            slope = (values[k + 1] - values[k]) / (knots[k + 1] - knots[k])
            hinge(name, knots[k], slope - previous)
            previous = slope
        hinge(name, knots[-1], -previous)

    def centered(name, coefficient, reference):
        nonlocal bias
        linear[idx[name]] += coefficient
        bias -= coefficient * reference

    # Adiposity remains the main signal. Additional effects reflect hepatocyte
    # injury and insulin resistance; all coefficients are specified by hand.
    centered('BMI', 0.11, 28.)
    centered('waist_circumference', 0.0725, 96.)
    centered('hip_circumference', -0.015, 103.)
    centered('height', -0.012, 166.)
    centered('male', 0.18, 0.)
    centered('told_diabetes', 0.425, 0.)
    centered('told_borderline_diabetes', 0.16, 0.)
    tg = np.array([10., 25., 50., 80., 120., 180., 270., 400., 650., 1000.])
    ggt = np.array([3., 7., 12., 20., 35., 60., 100., 180., 320., 600.])
    alt = np.array([5., 10., 15., 22., 35., 55., 90., 160., 300.])
    ast = np.array([8., 12., 18., 25., 40., 70., 130., 250.])
    spline('triglycerides', tg, 0.55 * np.log(tg / 110.))
    spline('GGT', ggt, 0.325 * np.log(ggt / 20.))
    spline('ALT', alt, 1.1 * np.log(alt / 20.))
    spline('AST', ast, -0.55 * np.log(ast / 22.))
    spline('age', [12., 20., 45., 60., 70., 80.],
           [-0.95, -0.525, 0., 0.195, 0.1875, 0.1])
    spline('HbA1c', [4.5, 5.5, 6.5, 8.5, 12.], [-0.175, 0., 0.475, 0.85, 0.9])
    spline('serum_glucose', [80., 95., 125., 180., 300.], [-0.1, 0., 0.175, 0.36, 0.475])
    spline('uric_acid', [3., 5.2, 8.5], [-0.22, 0., 0.33])
    # Cancel the small score offsets from the specified missing-value fills.
    centered('hip_circumference_missing', -0.045, 0.)
    centered('HbA1c_missing', 0.0175, 0.)

    w0 = np.zeros((len(classes), width), dtype=float)
    w0[positive] = linear
    b = np.zeros(len(classes), dtype=float)
    b[positive] = bias
    w2 = np.zeros((len(classes), len(hidden)), dtype=float)
    w2[positive] = output
    return {'W0': w0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': w2}
