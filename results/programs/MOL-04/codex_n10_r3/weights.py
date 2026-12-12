"""Hand-written aqueous-solubility model; no fitting or external I/O."""

import numpy as np


def build(features, classes):
    """Return an ESOL baseline plus 26 chemically motivated ReLU terms."""
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=np.float64)
    # Published ESOL coefficients, used as prior knowledge.
    for name, value in {
        "calc_logp": -0.63,
        "mol_wt": -0.0062,
        "n_rotatable": 0.066,
        "aromatic_proportion": -0.74,
    }.items():
        w[idx[name]] = value
    intercept = 0.16
    rows, biases, outputs = [], [], []

    def hinge(coefficients, bias, output):
        if isinstance(coefficients, dict):
            row = np.zeros(len(features), dtype=np.float64)
            for name, value in coefficients.items():
                row[idx[name]] = value
        else:
            row = np.array(coefficients, dtype=np.float64, copy=True)
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    def soluble_ion(group, onset, width, slope):
        # slope * min(max(-ESOL - onset, 0), width * group_count).
        # A missing group cancels exactly. This is a bounded allowance for
        # ionization, not a claim that the assay pH or pKa is known.
        row = -w.copy()
        hinge(row, -intercept - onset, slope)
        row[idx[group]] -= width
        hinge(row, -intercept - onset, -slope)

    soluble_ion("carboxylic_acid", 2.0, 4.0, 0.35)
    soluble_ion("amine_aliphatic", 2.0, 4.0, 0.35)
    soluble_ion("amidine", 1.0, 6.0, 0.5)
    soluble_ion("sulfonic_acid", 0.0, 8.0, 0.5)
    soluble_ion("quaternary_n", 0.0, 8.0, 0.5)

    # Additive partitioning/lattice proxies become less reliable at the
    # extremes. Halve the baseline slope below -6; cap its upper end at
    # 1.2. Subsequent structural corrections can exceed those boundaries.
    hinge(-w, -intercept - 6.0, 0.5)
    hinge(w, intercept - 1.2, -1.0)

    # Extra aromatic rings favor cohesive crystals; cap at three extras.
    hinge({"n_aromatic_rings": 1.0}, -1.0, -0.25)
    hinge({"n_aromatic_rings": 1.0}, -4.0, 0.25)

    # Modest, saturating hydration bonuses for hydroxyl groups.
    hinge({"phenol": 1.0}, 0.0, 0.3)
    hinge({"phenol": 1.0}, -2.0, -0.3)
    hinge({"hydroxyl": 1.0}, 0.0, 0.15)
    hinge({"hydroxyl": 1.0}, -3.0, -0.15)

    # Long nonpolar chains cost more hydration energy than ESOL implies.
    # Polar/aromatic atoms discount the proxy; the total penalty is <=0.9.
    tail = {"n_c": 1.0, "n_aromatic_atoms": -1.0,
            "n_o": -2.0, "n_n": -2.0}
    hinge(tail, -3.0, -0.15)
    hinge(tail, -9.0, 0.15)

    # Small molecules more often have low melting points and can reach
    # high molar concentrations. This bonus vanishes at 200 g/mol.
    hinge({"mol_wt": -0.005}, 1.0, 0.8)

    # Rigid, donor-rich heterocycles form strong crystal networks despite
    # favorable logP. Exclude OH/acid donors and discount flexibility.
    # The maximum lattice-network penalty is 1.5 log units.
    network = {"n_hbd": 1.0, "hydroxyl": -1.0, "phenol": -1.0,
               "carboxylic_acid": -1.0, "aromatic_proportion": 1.0,
               "n_rotatable": -0.2}
    hinge(network, -2.0, -0.5)
    hinge(network, -5.0, 0.5)

    # Additional polar-solvent allowance for small N/O-containing
    # molecules, discounted by rings, amides, and non-OH donor networks.
    solvent = {"mol_wt": -0.005, "n_rings": -0.2, "n_hbd": -0.2,
               "hydroxyl": 0.2, "phenol": 0.2,
               "carboxylic_acid": 0.2, "amide": -0.25}
    hinge(solvent, 1.0, 0.7)
    solvent["n_o"] = -1.0
    solvent["n_n"] = -1.0
    hinge(solvent, 1.0, -0.7)

    # For large molecules, molecular weight is an increasingly imperfect
    # lattice-energy proxy. Reduce its marginal penalty above 500 g/mol.
    hinge({"mol_wt": 1.0}, -500.0, 0.003)

    return {
        "W0": w.reshape(1, -1),
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.array(rows, dtype=np.float64),
        "b1": np.array(biases, dtype=np.float64),
        "W2": np.array([outputs], dtype=np.float64),
    }
