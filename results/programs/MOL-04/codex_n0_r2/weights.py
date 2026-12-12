import numpy as np


def build(features, classes):
    """Hand-set hydration, molecular-size, packing, and ionization model.

    All constants below are chemical judgments, not estimates from data.
    The returned arrays implement one affine term and one ReLU layer.
    """
    if len(classes) != 1:
        raise ValueError('This model predicts one solubility target.')
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError('Feature names must be unique.')

    w0 = np.zeros(len(features), dtype=np.float64)
    hidden_rows, hidden_biases, output_weights = [], [], []

    def linear(name, weight):
        w0[idx[name]] += weight

    def hinge(coefficients, bias, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        hidden_rows.append(row)
        hidden_biases.append(bias)
        output_weights.append(weight)

    def capped_count(name, first, second=0.0):
        # For integer counts: first contribution, second contribution,
        # then no further increase. This avoids adding full pH effects
        # independently for every ionizable site.
        linear(name, first)
        hinge({name: 1.0}, -1.0, second - first)
        if second:
            hinge({name: 1.0}, -2.0, -second)

    # Neutral-solute baseline: transfer from water to an organic phase is
    # unfavorable to aqueous solubility. Size and aromaticity also proxy
    # cohesive crystal energy; flexibility modestly offsets packing.
    for name, weight in {
        'calc_logp': -0.90,
        'mol_wt': -0.0035,
        'aromatic_proportion': -0.25,
        'n_rotatable': 0.04,
        'n_aliphatic_rings': -0.08,
        'n_hbd': -0.08,
        'amide': -0.12,
        'sulfonamide': -0.15,
        'aromatic_nh': -0.15,
    }.items():
        linear(name, weight)

    # Extended aromatic surfaces pack particularly well. Rotatable bonds
    # weaken this proxy; the first aromatic ring has no extra penalty.
    hinge({'n_aromatic_rings': 1.0, 'n_rotatable': -0.20}, -1.0, -0.50)
    hinge({'n_aromatic_atoms': 1.0, 'n_rotatable': -1.0}, -6.0, -0.04)
    hinge({'aromatic_n': 1.0, 'aromatic_nh': 1.0,
           'n_rotatable': -0.30}, -1.0, -0.25)

    # Long, poorly hydrated alkyl segments need a stronger size penalty
    # than the baseline. Cap it by chain flexibility so saturated ring
    # systems are not treated as equally long open hydrocarbon chains.
    # R(e) - R(e - (1 + 2*rotatable)) = min(R(e), 1 + 2*rotatable).
    exposed_alkyl = {
        'n_c': 1.0, 'n_aromatic_atoms': -1.0,
        'aromatic_n': 1.0, 'aromatic_nh': 1.0,
        'n_hba': -2.0, 'n_hbd': -1.0,
    }
    hinge(exposed_alkyl, 0.0, -0.25)
    limited_alkyl = dict(exposed_alkyl)
    limited_alkyl['n_rotatable'] = -2.0
    hinge(limited_alkyl, -1.0, 0.25)

    # Extrapolating logP alone overstates the solubility of very polar
    # solids. Below zero its effective slope is -0.35. Very hydrophobic
    # compounds approach the approximately unit transfer-energy slope.
    hinge({'calc_logp': -1.0}, 0.0, -0.55)
    hinge({'calc_logp': 1.0}, -5.0, -0.10)

    # Small accepting molecules can be liquids or readily miscible.
    # The correction fades at 150 Da and is reduced for groups likely
    # to form strong crystal hydrogen bonds. It is zero without an HBA.
    # R(s) - R(s - HBA) = min(R(s), HBA), for actual nonnegative counts.
    small_polar = {
        'mol_wt': -0.01,
        'amide': -0.80,
        'carboxylic_acid': -0.60,
        'sulfonamide': -0.40,
        'phenol': -0.20,
        'aromatic_nh': -0.20,
    }
    hinge(small_polar, 1.50, 0.80)
    small_polar_gate = dict(small_polar)
    small_polar_gate['n_hba'] = -1.0
    hinge(small_polar_gate, 1.50, -0.80)

    # Modest hydration residuals for neutral functional groups. Most of
    # their hydration is already represented by the calculated logP.
    linear('phenol', 0.15)
    hinge({'phenol': 1.0}, -2.0, -0.15)
    linear('carbonyl', 0.20)
    hinge({'carbonyl': 1.0}, -2.0, -0.20)

    # Structures are neutralized, but measurements can include ionized
    # solute. Use modest, saturating average effects because pH is absent.
    capped_count('carboxylic_acid', 0.45, 0.15)
    capped_count('amine_aliphatic', 0.85, 0.20)
    capped_count('amine_aromatic', 0.15)
    capped_count('aromatic_n', 0.15)
    capped_count('amidine', 1.10, 0.20)
    capped_count('sulfonic_acid', 1.20, 0.30)
    capped_count('quaternary_n', 0.60)

    # Either sign of permanent net charge favors hydration; cap the
    # contribution at two charge units. Quaternary N adds a small
    # structural contribution above this net-charge contribution.
    hinge({'net_charge': 1.0}, 0.0, 0.90)
    hinge({'net_charge': 1.0}, -2.0, -0.90)
    hinge({'net_charge': -1.0}, 0.0, 0.90)
    hinge({'net_charge': -1.0}, -2.0, -0.90)

    # Acid/base pairs can form zwitterionic crystals. Subtract 1.25 per
    # possible pair, rather than adding two independent ionization gains.
    # min(a,b) = (a+b-R(a-b)-R(b-a))/2 for nonnegative group counts.
    acid = {'carboxylic_acid': 1.0, 'sulfonic_acid': 1.0}
    base = {'amine_aliphatic': 1.0, 'amidine': 1.0,
            'quaternary_n': 1.0}
    for name in (*acid, *base):
        linear(name, -0.625)
    difference = dict(acid)
    difference.update({name: -value for name, value in base.items()})
    hinge(difference, 0.0, 0.625)
    hinge({name: -value for name, value in difference.items()}, 0.0, 0.625)

    return {
        'W0': w0.reshape(1, -1),
        'b': np.array([0.45], dtype=np.float64),
        'W1': np.stack(hidden_rows),
        'b1': np.asarray(hidden_biases, dtype=np.float64),
        'W2': np.asarray(output_weights, dtype=np.float64).reshape(1, -1),
    }
