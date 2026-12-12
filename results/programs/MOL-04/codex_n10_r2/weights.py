import numpy as np


def build(features, classes):
    """Hand-specified hydration, crystal-packing, and ionization terms."""
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros((1, len(features)), dtype=float)
    for name, value in {
        'calc_logp': -1.00,
        'mol_wt': -0.0025,
        'aromatic_proportion': -0.50,
        'n_rotatable': 0.05,
        'n_aromatic_rings': -0.30,
        'n_aliphatic_rings': -0.15,
        'n_hbd': -0.20,
        'amide': -0.30,
        'sulfonamide': -0.30,
        'aromatic_nh': -0.20,
        'amine_aliphatic': 0.35,
        'carboxylic_acid': 0.25,
        'quaternary_n': 1.00,
        'sulfonic_acid': 1.00,
    }.items():
        w[0, idx[name]] = value
    hidden = []
    offsets = []
    outputs = []

    def unit(row, offset, output):
        hidden.append(row.copy())
        offsets.append(offset)
        outputs.append(output)

    row = np.zeros(len(features), dtype=float)
    row[idx['calc_logp']] = -1.0
    unit(row, -0.50, -0.80)

    # Extreme calculated partition coefficients and mass are less reliable
    # as proportional free-energy / melting-point proxies.
    row = np.zeros(len(features), dtype=float)
    row[idx['calc_logp']] = 1.0
    unit(row, -5.0, 0.40)
    row = np.zeros(len(features), dtype=float)
    row[idx['mol_wt']] = 1.0
    unit(row, -500.0, 0.0025)

    # Small compounds can reach high molar concentrations. Hydrogen bonds
    # aid hydration, but repeated OH groups also stabilize the crystal.
    row = np.zeros(len(features), dtype=float)
    row[idx['mol_wt']] = -1.0 / 180.0
    unit(row, 1.0, 0.60)
    row = np.zeros(len(features), dtype=float)
    row[idx['hydroxyl']] = 1.0
    unit(row, 0.0, 0.25)
    unit(row, -2.0, -0.20)
    row = np.zeros(len(features), dtype=float)
    row[idx['phenol']] = 1.0
    unit(row, 0.0, 0.20)
    unit(row, -2.0, -0.15)

    # A molecule bearing both acid and base can form a zwitterionic solid.
    # -0.75 * min(acid_count, base_count), expressed using ReLU identities.
    row = np.zeros(len(features), dtype=float)
    row[idx['carboxylic_acid']] = 1.0
    row[idx['amine_aliphatic']] = 1.0
    unit(row, 0.0, -0.375)
    row[idx['amine_aliphatic']] = -1.0
    unit(row, 0.0, 0.375)
    unit(-row, 0.0, 0.375)

    # Strong bases and permanent charges receive hydration allowances.
    for name, cap, benefit in (
        ('amidine', 1.0, 0.50),
    ):
        row = np.zeros(len(features), dtype=float)
        row[idx[name]] = 1.0
        unit(row, 0.0, benefit)
        unit(row, -cap, -benefit)
    row = np.zeros(len(features), dtype=float)
    row[idx['net_charge']] = 1.0
    unit(row, 0.0, 0.50)
    unit(-row, 0.0, 0.50)

    # Nonpolar aliphatic molecules hydrate particularly poorly.
    row = np.zeros(len(features), dtype=float)
    row[idx['aromatic_proportion']] = -1.0
    row[idx['n_hba']] = -1.0
    row[idx['n_hbd']] = -1.0
    unit(row, 1.0, -0.50)

    # In unbuffered water, weak-ion solubility approaches sqrt(K * S0).
    # A pair of hinges gates and caps the correction by group count.
    neutral = w[0].copy()
    for name in ('amine_aliphatic', 'carboxylic_acid',
                 'quaternary_n', 'sulfonic_acid'):
        neutral[idx[name]] = 0.0
    for group, dissociation_log in (
        ('carboxylic_acid', 4.0), ('amine_aliphatic', 4.5)
    ):
        row = -neutral.copy()
        unit(row, -0.50 - dissociation_log, 0.50)
        row[idx[group]] -= 3.0
        unit(row, -0.50 - dissociation_log, -0.50)
    return {
        'W0': w, 'b': np.array([0.50]),
        'W1': np.array(hidden), 'b1': np.array(offsets),
        'W2': np.array([outputs]),
    }
