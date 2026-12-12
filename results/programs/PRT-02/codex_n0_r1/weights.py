"""Hand-set peptide CCS model. No observations, training, or fitted parameters."""

import numpy as np


def build(features, classes):
    """Return a charge-specific mass spline plus weak composition corrections."""
    if len(classes) != 1:
        raise ValueError("This model predicts one CCS target.")
    idx = {name: i for i, name in enumerate(features)}
    width = len(features)
    W0 = np.zeros((1, width), dtype=np.float64)
    b = np.zeros(1, dtype=np.float64)
    rows, biases, outputs = [], [], []

    def linear(name, value):
        W0[0, idx[name]] += value

    def hidden(coefficients, bias, output):
        row = np.zeros(width, dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    # Compact collision area scales approximately as volume^(2/3).
    # 75 A^2 is a fixed collision-envelope offset; 2.50 sets the effective
    # area scale. These are physical scale estimates, not fitted constants.
    # Additional charge expands a peptide. An inverse-radius dependence is
    # a deliberately simple proxy for its Coulomb energy. At the reference
    # masses, the added areas are 65 A^2 (3+) and 135 A^2 (4+).
    # For unusually small ions, a contour-length cap avoids divergence.
    def mass_curve(mass, charge):
        compact = 75.0 + 2.50 * mass ** (2.0 / 3.0)
        if charge == 2:
            return compact
        if charge == 3:
            extra = min(65.0 * (2000.0 / mass) ** (1.0 / 3.0),
                        0.12 * mass)
        else:
            extra = min(135.0 * (2500.0 / mass) ** (1.0 / 3.0),
                        0.20 * mass)
        return compact + extra

    # Evaluate the explicit physical rule at fixed knots. Secant slopes
    # merely encode its piecewise-linear interpolation; there is no fit or
    # optimization against either real or invented target observations.
    knots = np.array([
        450.0, 600.0, 800.0, 950.0, 1100.0, 1300.0, 1550.0,
        1850.0, 2200.0, 2600.0, 3100.0, 3700.0, 4500.0,
        5500.0, 6800.0, 8500.0, 10500.0,
    ])

    # A 55-residue peptide is below 10,300 Da even if all residues are W.
    # This gate therefore disables every spline unit for the other charges
    # over the entire specified domain, including carbamidomethylated C.
    gate = 20000.0
    for charge in (2, 3, 4):
        indicator = "charge_is_" + str(charge)
        values = np.array([mass_curve(m, charge) for m in knots])
        slopes = np.diff(values) / np.diff(knots)
        linear(indicator, values[0] - slopes[0] * knots[0])
        hidden({"mass": 1.0, indicator: gate}, -gate, slopes[0])
        for k in range(1, len(knots) - 1):
            hidden({"mass": 1.0, indicator: gate},
                   -gate - knots[k], slopes[k] - slopes[k - 1])

    # A little more backbone at fixed mass can increase the collision area.
    # Center this term around a typical 111-Da residue, excluding water.
    linear("length", 1.8)
    linear("mass", -1.8 / 111.0)
    b[0] += 1.8 * 18.010565 / 111.0

    # Weak shape priors, centered using round proteomic composition priors.
    # Glycine flexibility, proline turns, aromatic packing, and polar/ionic
    # contacts can favor compact conformers. These signs are uncertain for
    # individual sequences, so effects stay below one A^2 per residue.
    corrections = (
        ("n_G", -0.90, 0.07),
        ("n_P", -0.80, 0.05),
        ("n_aromatic", -0.80, 0.08),
        ("n_acidic", -0.65, 0.12),
        ("n_N", -0.35, 0.04),
        ("n_Q", -0.35, 0.04),
        ("n_K", 0.80, 0.06),
        ("n_R", -0.60, 0.05),
    )
    for name, coefficient, fraction in corrections:
        linear(name, coefficient)
        linear("length", -coefficient * fraction)

    # More protons than basic side chains plus the N terminus mildly favor
    # expansion. This is a small adjustment, not a protonation-site model.
    hidden({"charge": 1.0, "n_basic": -1.0}, -1.0, 4.0)

    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray([outputs], dtype=np.float64),
    }
