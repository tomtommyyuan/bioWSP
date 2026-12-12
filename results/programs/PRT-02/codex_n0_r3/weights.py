"""Hand-set, nitrogen CCS priors for unmodified tryptic peptide ions.

There is no training or parameter estimation. The hidden units implement
piecewise-linear interpolation of three explicitly chosen mass-size laws.
All outputs are in square angstroms and all input features are unscaled.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 31 or len(idx) != 31 or len(classes) != 1:
        raise ValueError("Expected 31 distinct descriptors and one CCS target")

    w0 = np.zeros((1, len(features)), dtype=np.float64)
    bias = np.zeros(1, dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    output_weights = []

    def linear(name, coefficient):
        w0[0, idx[name]] += coefficient

    def hinge(coefficients, offset, output_coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(offset)
        output_weights.append(output_coefficient)

    # A compact body's area is sublinear in mass. Finite collision-gas size,
    # conformational relaxation and charge-dependent elongation modify the
    # ideal M**(2/3) scaling. These are deliberately rounded physical priors,
    # not measured or fitted reference points.
    # Entries are (charge, CCS at 1500 Da, mass exponent).
    size_laws = ((2, 420.0, 0.58), (3, 480.0, 0.52), (4, 545.0, 0.50))
    mass_knots = np.array(
        [400.0, 600.0, 800.0, 1000.0, 1250.0, 1500.0, 1750.0,
         2000.0, 2250.0, 2500.0, 3000.0, 3500.0, 4500.0,
         6000.0, 8000.0, 11000.0],
        dtype=np.float64,
    )

    # Even 55 tryptophans have neutral mass below 11000 Da. A 16000-Da
    # offset therefore turns off every unit for an unselected charge.
    # The intercept is selected by the same exact one-hot feature.
    gate = 16000.0
    for charge, reference_ccs, exponent in size_laws:
        selector = "charge_is_" + str(charge)
        values = reference_ccs * (mass_knots / 1500.0) ** exponent
        slopes = np.diff(values) / np.diff(mass_knots)
        linear(selector, values[0] - slopes[0] * mass_knots[0])
        hinge({"mass": 1.0, selector: gate}, -gate, slopes[0])
        for knot, change in zip(mass_knots[1:-1], np.diff(slopes)):
            hinge({"mass": 1.0, selector: gate}, -gate - knot, change)

    # Small deviations from the mass-only prediction. At a given mass,
    # extra backbone residues add a little exposed area. 111 Da is a
    # rounded average residue mass; 18 Da accounts for terminal water.
    linear("length", 0.8)
    linear("mass", -0.8 / 111.0)
    bias[0] += 0.8 * 18.0 / 111.0

    # Weak structural priors: glycine facilitates tight turns; proline
    # weakly favors stiff, exposed backbone; arginine and acidic residues
    # can stabilize compact hydrogen-bonded or salt-bridged structures.
    # These adjustments are intentionally small because sequence order,
    # protonation sites and conformer populations are unavailable.
    linear("n_G", -0.8)
    linear("n_P", 0.7)
    linear("n_R", -1.2)
    linear("n_K", 0.3)
    linear("n_acidic", -0.5)
    linear("n_N", -0.2)
    linear("n_Q", -0.2)

    # Only surplus basic sites receive this additional compaction prior.
    hinge({"n_basic": 1.0, "charge": -1.0}, 0.0, -1.0)

    # Hydropathy, m/z and overlapping composition summaries are otherwise
    # unused: mass and charge already supply the principal size variables,
    # and aqueous hydrophobic collapse is not a gas-phase assumption.
    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.asarray(output_weights, dtype=np.float64)[None, :],
    }
