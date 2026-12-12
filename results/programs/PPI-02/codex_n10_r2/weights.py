import numpy as np


def build(features, classes):
    """Hand-set interface energetics; positive output means weaker binding."""
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 52 or list(classes) != ['ddg_kcal_mol']:
        raise ValueError('Unexpected feature or target schema')
    rows, biases, outputs = [], [], []

    def unit(terms, bias, output):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    def shifted(terms, extra):
        result = dict(terms)
        for name, value in extra.items():
            result[name] = result.get(name, 0.0) + value
        return result

    # A dimensionless measure of local interface engagement. Surface burial
    # dominates; close contacts retain a signal at small or noisy SASA values.
    contact = {'sasa_buried_A2': 0.012, 'partner_atoms_5A': 0.006}
    cap = 1.8

    # Effective side-chain contributions at unit engagement, in kcal/mol.
    # Alanine is the reference. Aromatic/arginine hotspots get the largest
    # contributions; polar groups are discounted without partner chemistry.
    contribution = {
        'A': 0.00, 'C': 0.50, 'D': 0.90, 'E': 1.00,
        'F': 1.30, 'G': -0.10, 'H': 1.00, 'I': 0.95,
        'K': 0.85, 'L': 1.00, 'M': 0.90, 'N': 0.80,
        'P': 0.45, 'Q': 0.85, 'R': 1.20, 'S': 0.55,
        'T': 0.65, 'V': 0.80, 'W': 1.65, 'Y': 1.45,
    }
    # For a binary identity I, relu(z)-relu(z-cap*I) is
    # I*clip(z,0,cap). Shared relu(z) terms cancel between WT and mutant.
    for aa, energy in contribution.items():
        if energy:
            unit(shifted(contact, {'wt_' + aa: -cap}), 0.0, -energy)
            unit(shifted(contact, {'mut_' + aa: -cap}), 0.0, energy)

    # Native interfaces have already selected tolerable geometry. A modest
    # positive prior captures disruption not resolved by residue properties.
    unit(contact, 0.0, 0.36)
    unit(contact, -0.5, -0.36)

    # A tightly occluded interface has fewer routes for solvent relaxation.
    # Apply a small additional cost only after burial outweighs exposure.
    unit({'sasa_buried_A2': 0.004, 'sasa_bound_A2': -0.002}, -0.08, 1.0)

    # Increasing side-chain size cannot reliably create ideal new contacts.
    # Twice min(max(delta_atoms,0)*0.20, contact). The uncertainty in
    # accommodating new atoms offsets optimistic gains from residue chemistry.
    unit({'d_sidechain_heavy_atoms': 0.20}, 0.0, 2.0)
    unit(shifted({name: -value for name, value in contact.items()},
                 {'d_sidechain_heavy_atoms': 0.20}), 0.0, -2.0)

    # Contact-limited loss or introduction of formal charge. Sign reversal
    # is a larger perturbation than neutralization. This is exactly
    # 0.15*min(contact, abs(delta_charge)) when contact is nonnegative.
    unit({'d_formal_charge': 1.0}, 0.0, 0.15)
    unit({'d_formal_charge': -1.0}, 0.0, 0.15)
    unit(contact, 0.0, 0.30)
    unit(shifted(contact, {'d_formal_charge': 1.0}), 0.0, -0.15)
    unit(shifted(contact, {'d_formal_charge': -1.0}), 0.0, -0.15)

    # Backbone entropy and conformational restrictions deserve separate terms.
    # A small own-side packing contribution allows some non-interface effects.
    backbone = {
        'sasa_buried_A2': 0.006,
        'partner_atoms_5A': 0.012,
        'own_side_atoms_8A': 0.001,
    }
    for name, energy in (('mut_G', 0.35), ('mut_P', 0.85),
                         ('wt_G', 0.15), ('wt_P', 0.20)):
        unit(backbone, 0.0, energy)
        unit(shifted(backbone, {name: -1.0}), 0.0, -energy)

    return {
        'W0': np.zeros((1, len(features)), dtype=np.float64),
        'b': np.array([0.04], dtype=np.float64),
        'W1': np.stack(rows),
        'b1': np.asarray(biases, dtype=np.float64),
        'W2': np.asarray([outputs], dtype=np.float64),
    }
