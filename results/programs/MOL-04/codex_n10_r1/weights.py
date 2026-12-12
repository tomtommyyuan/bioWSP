"""Hand-specified aqueous-solubility model; no data access or fitting."""

import numpy as np


def build(features, classes):
    """Return a physical baseline with bounded ionization corrections."""
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros((1, len(features)), dtype=np.float64)
    for name, value in {
        'calc_logp': -0.63,
        'mol_wt': -0.0062,
        'n_rotatable': 0.066,
        'aromatic_proportion': -0.74,
    }.items():
        w[0, idx[name]] = value
    rows, biases, outputs = [], [], []

    def hinge(terms, offset, scale):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(offset)
        outputs.append(scale)

    def capped_count(name, scale, cap=1.0):
        w[0, idx[name]] += scale
        hinge({name: 1.0}, -cap, -scale)

    # Ionization can raise measured solubility above neutral solubility.
    # Benefits saturate: multiple sites do not imply independent pH shifts.
    capped_count('carboxylic_acid', 0.35, 2.0)
    capped_count('amine_aliphatic', 0.60)
    capped_count('amine_aromatic', 0.15)
    capped_count('aromatic_n', 0.10, 2.0)
    capped_count('amidine', 0.80)
    capped_count('sulfonic_acid', 1.00)
    capped_count('quaternary_n', 1.50)

    # Directional hydrogen-bond networks can stabilize the solid lattice.
    capped_count('amide', -0.18, 3.0)
    capped_count('sulfonamide', -0.15, 2.0)
    capped_count('aromatic_nh', -0.12, 2.0)
    hinge({'n_hbd': 1.0}, -2.0, -0.20)
    hinge({'n_hbd': 1.0}, -6.0, 0.20)

    # Additional aromatic rings promote stable, tightly packed crystals.
    hinge({'n_aromatic_rings': 1.0}, -1.0, -0.18)

    # The logP baseline is too permissive for nonpolar aliphatic surface.
    # Polar surface and cyclization temper the exposed-chain correction.
    nonpolar_surface = {
        'n_c': 1.0,
        'n_aromatic_atoms': -1.0,
        'tpsa': -0.60,
        'n_aliphatic_rings': -2.0,
    }
    hinge(nonpolar_surface, 0.0, -0.22)
    hinge(nonpolar_surface, -8.0, 0.22)

    # Very negative calculated logP cannot indefinitely defeat the lattice
    # energy of polyols and other strongly hydrogen-bonded solids.
    hinge({'calc_logp': -1.0}, 0.0, -0.30)
    hinge({'calc_logp': -1.0}, -4.0, 0.30)

    # Linear mass and partition penalties extrapolate poorly to very large
    # molecules and highly lipophilic structures; retain a weaker slope.
    hinge({'mol_wt': 1.0}, -500.0, 0.0040)
    hinge({'calc_logp': 1.0}, -6.0, 0.25)

    return {
        'W0': w,
        'b': np.array([0.16], dtype=np.float64),
        'W1': np.array(rows, dtype=np.float64),
        'b1': np.array(biases, dtype=np.float64),
        'W2': np.array([outputs], dtype=np.float64),
    }
