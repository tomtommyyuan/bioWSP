"""Hand-written binding ddG model, with positive output for weaker binding.

All parameters are fixed biochemical assumptions. build() uses only feature
names and numpy; it reads no files, starts no processes, and fits nothing.
The optional hidden layer contains exactly 64 ReLU units.
"""

import numpy as np


# Effective alanine-scanning energies per buried A^2 and saturation energies.
# Aromatic rings and arginine have a greater potential to form binding hotspots.
RESIDUE_ENERGIES = (
    ("C", 0.010, 1.50),
    ("DE", 0.006, 1.00),
    ("F", 0.018, 3.00),
    ("H", 0.012, 2.00),
    ("ILM", 0.012, 2.00),
    ("K", 0.008, 1.50),
    ("NQ", 0.008, 1.50),
    ("P", 0.008, 1.00),
    ("R", 0.018, 3.00),
    ("S", 0.004, 0.70),
    ("T", 0.006, 1.00),
    ("V", 0.009, 1.50),
    ("W", 0.025, 4.50),
    ("Y", 0.022, 4.00),
)


def build(features, classes):
    if len(features) != 52 or len(set(features)) != 52 or len(classes) != 1:
        raise ValueError("Expected 52 distinct features and one regression target")
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    rows, biases, output = [], [], []

    def unit(coefficients, bias, amplitude):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(bias)
        output.append(amplitude)

    # Buried area is the direct desolvation measure. Avoid double-counting it
    # through contact counts or assigning an energy to unburied surface.
    for residues, slope, ceiling in RESIDUE_ENERGIES:
        for prefix, direction in (("wt_", 1.0), ("mut_", -1.0)):
            coefficients = {"sasa_buried_A2": slope}
            for residue in residues:
                coefficients[prefix + residue] = 1000.0
            unit(coefficients, -1000.0, direction)
            unit(coefficients, -1000.0 - ceiling, -direction)

    # New side chains seldom realize their full theoretical contact benefit
    # without repacking. Offset much of a predicted gain, only at the interface.
    growth = {}
    for residues, slope, ceiling in RESIDUE_ENERGIES:
        for residue in residues:
            growth["mut_" + residue] = 0.75 * 100.0 * slope
            growth["wt_" + residue] = -0.75 * 100.0 * slope
    unit(growth, 0.0, 1.0)
    growth_at_interface = dict(growth)
    growth_at_interface.update({"sasa_buried_A2": -0.015})
    unit(growth_at_interface, 0.0, -1.0)

    # Charge reversals can both remove attraction and introduce repulsion.
    for direction in (-1.0, 1.0):
        unit({"d_formal_charge": direction * 0.8,
              "sasa_buried_A2": 0.005,
              "partner_atoms_5A": 0.020}, -1.6, 0.45)

    for residue, value in (("G", 0.06), ("P", 0.12)):
        for direction in (-1.0, 1.0):
            unit({"mut_" + residue: direction,
                  "wt_" + residue: -direction}, 0.0, value)
    w0[0, idx["mut_A"]] = -0.04
    w0[0, idx["wt_A"]] = 0.04

    return {
        "W0": w0,
        "b": np.array([0.08], dtype=np.float64),
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray([output], dtype=np.float64),
    }
