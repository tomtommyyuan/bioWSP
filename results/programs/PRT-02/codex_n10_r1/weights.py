"""Hand-set peptide collision cross sections; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros((1, len(features)), dtype=float)
    hidden, biases, output = [], [], []

    def coefficient(name, value):
        w[0, idx[name]] += value

    def hinge(terms, bias, scale):
        row = np.zeros(len(features), dtype=float)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        biases.append(bias)
        output.append(scale)

    # Sublinear mass laws represent geometric growth together with a finite
    # nitrogen collision shell. Approximate each smooth law with explicitly
    # chosen knots, using exact ReLU slope changes.
    knots = np.array([500., 750., 1000., 1250., 1500., 1800., 2200.,
                      2700., 3300., 4100., 5000., 6500.])
    areas = (7.5 * 1500. ** 0.55) * (knots / 1500.) ** 0.525
    slopes = np.diff(areas) / np.diff(knots)
    coefficient("mass", slopes[0])
    intercept = areas[0] - slopes[0] * knots[0]
    for j in range(1, len(knots) - 1):
        hinge({"mass": 1.}, -knots[j], slopes[j] - slopes[j - 1])

    # Higher charge states retain a more extended backbone as mass grows.
    # Use a slightly higher mass exponent for those states, joined at 1500 Da.
    extended = (7.5 * 1500. ** 0.55) * (knots / 1500.) ** 0.575
    delta = extended - areas
    delta_slopes = np.diff(delta) / np.diff(knots)
    delta_intercept = delta[0] - delta_slopes[0] * knots[0]
    coefficient("charge_is_3", delta_intercept)
    coefficient("charge_is_4", delta_intercept)
    gate = {"mass": 1., "charge_is_3": 20000., "charge_is_4": 20000.}
    hinge(gate, -20000., delta_slopes[0])
    for j in range(1, len(knots) - 1):
        hinge(gate, -20000. - knots[j], delta_slopes[j] - delta_slopes[j - 1])

    # Additional charges favor extended conformers through repulsion.
    # Repulsion matters most when the ion has little material per charge.
    # Gate each positive-part term to one charge state using its indicator.
    coefficient("charge_is_2", -10.)
    coefficient("charge_is_3", 10.)
    coefficient("charge_is_4", 20.)
    hinge({"mass": -0.04, "charge_is_3": 1000.}, -870., 1.)
    hinge({"mass": -0.05, "charge_is_4": 1000.}, -760., 1.)

    # Composition effects are deliberately small compared with mass.
    # Glycine permits folding; proline disrupts compact secondary structure;
    # hydrophobic groups and acidic/basic contacts can stabilize compact ions.
    coefficient("n_G", -1.2)
    coefficient("n_P", 1.5)
    coefficient("n_acidic", -0.7)
    coefficient("n_aromatic", -0.5)
    coefficient("kd_sum", -0.12)

    return {"W0": w, "b": np.array([intercept]),
            "W1": np.array(hidden), "b1": np.array(biases),
            "W2": np.array([output])}
