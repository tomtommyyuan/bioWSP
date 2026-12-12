"""Hand-set peptide CCS model; no observations or fitted parameters are used."""

import numpy as np


# Entries are (reference mass in Da, compact area in A^2, mass exponent,
# charge-driven area increment in A^2).
CHARGE_LAWS = {
    2: (1500.0, 410.0, 0.50, 0.0),
    3: (1500.0, 410.0, 0.55, 75.0),
    4: (1500.0, 410.0, 0.55, 180.0),
}
COMPOSITION_SCALE = 2.0
AREA_OFFSET = 3.0


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    bias = np.array([AREA_OFFSET], dtype=np.float64)
    hidden = []
    hidden_bias = []
    output = []

    def linear(name, value):
        w0[0, idx[name]] += value

    def charge_curve(charge, knots, values):
        # The gate is inactive for the other charges throughout the specified
        # peptide mass range. Its size is an analytic bound, not learned.
        gate = 100000.0
        slopes = np.diff(values) / np.diff(knots)
        linear("charge_is_" + str(charge), values[0] - slopes[0] * knots[0])
        for knot, coefficient in zip(
            np.r_[0.0, knots[1:-1]], np.r_[slopes[0], np.diff(slopes)]
        ):
            row = np.zeros(len(features), dtype=np.float64)
            row[idx["mass"]] = 1.0
            row[idx["charge_is_" + str(charge)]] = gate
            hidden.append(row)
            hidden_bias.append(-gate - knot)
            output.append(coefficient)

    # Secants of an explicitly chosen analytic law, not a regression. The
    # positive end slopes also give sensible extrapolation outside the knots.
    knots = np.array([
        500., 750., 1000., 1250., 1500., 1750., 2000., 2250.,
        2500., 3000., 3500., 4000., 5000., 6500., 9000.,
    ])
    for charge, (reference_mass, reference_ccs, exponent, expansion) in CHARGE_LAWS.items():
        areas = reference_ccs * (knots / reference_mass) ** exponent + expansion
        if charge == 3:
            # A short chain has limited room to expand, while a long chain
            # can accommodate three charges in a more compact structure.
            short_chain = np.clip((1500.0 - knots) * 0.08, 0.0, 60.0)
            long_chain = np.clip((knots - 2500.0) * 0.02, 0.0, 60.0)
            areas = areas - short_chain - long_chain
        charge_curve(charge, knots, areas)

    # At fixed mass, more residues give a longer backbone. The other small
    # corrections represent flexibility, turns, packing and salt bridges.
    linear("length", COMPOSITION_SCALE)
    linear("mass", -COMPOSITION_SCALE / 111.0)
    for name, coefficient in {
        "n_G": -1.0,
        "n_P": -1.5,
        "n_acidic": -0.5,
        "n_R": -1.0,
        "n_aromatic": -0.5,
        "n_I": 0.5,
        "n_L": 0.5,
        "n_V": 0.5,
    }.items():
        linear(name, COMPOSITION_SCALE * coefficient)

    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden, dtype=np.float64),
        "b1": np.asarray(hidden_bias, dtype=np.float64),
        "W2": np.asarray([output], dtype=np.float64),
    }
