"""Hand-written binding ddG model; positive predictions mean weaker binding.

All constants are physical heuristics or the task's supplied training median.
The 16 ReLU units implement contact-limited chemical changes and short-contact
penalties. No data access, randomness, fitting, or external calculations occur.
"""
import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    rows, offsets, coefficients = [], [], []

    def vector(values):
        out = np.zeros(n, dtype=np.float64)
        for name, value in values.items():
            out[idx[name]] = value
        return out

    def hinge(v, coefficient, offset=0.0):
        rows.append(v.copy())
        offsets.append(offset)
        coefficients.append(coefficient)

    def cap_positive(change, budget, coefficient):
        # For nonnegative budget: relu(change) - relu(change - budget)
        # equals min(max(change, 0), budget).
        hinge(change, coefficient)
        hinge(change - budget, -coefficient)

    # Upper bound on contact energy removed by a mutation. Aromatics and
    # arginine can be hotspots; polar side chains can make hydrogen bonds.
    potential = {
        'A': 0.10, 'C': 0.80, 'D': 1.20, 'E': 1.20, 'F': 2.00,
        'G': 0.00, 'H': 1.40, 'I': 1.50, 'K': 1.40, 'L': 1.50,
        'M': 1.50, 'N': 1.20, 'P': 0.80, 'Q': 1.20, 'R': 2.20,
        'S': 0.60, 'T': 0.60, 'V': 1.20, 'W': 3.00, 'Y': 2.50,
    }
    loss = vector({f'{block}_{aa}': sign * value
                   for block, sign in [('wt', 1), ('mut', -1)]
                   for aa, value in potential.items()})
    budget = vector({'sasa_buried_A2': 0.014,
                     'partner_atoms_5A': 0.012,
                     'partner_atoms_8A': 0.001})
    cap_positive(loss, budget, 1.00)
    # Newly introduced contacts need suitable geometry, which is unobserved.
    cap_positive(-loss, budget, -0.30)

    charge = vector({'d_formal_charge': 1.0})
    cap_positive(charge, budget, 0.18)
    cap_positive(-charge, budget, 0.18)

    growth = vector({'d_sidechain_heavy_atoms': 1.0})
    cap_positive(growth, budget, 0.10)

    glycine = vector({'mut_G': 1.0, 'wt_G': -1.0})
    cap_positive(glycine, budget, 0.20)
    # Proline constrains the backbone and removes an amide hydrogen.
    proline = vector({'mut_P': 1.0, 'wt_P': -1.0})
    cap_positive(proline, budget, 0.70)

    # A sub-3.5 A contact is compatible with a hydrogen bond. Count a small
    # additional loss only when the mutation removes the relevant chemistry;
    # no atom identities or bond geometry are available to establish a bond.
    for group, coefficient in [('DEKR', 0.35), ('HNQSTWY', 0.18)]:
        close_contact = vector({'min_dist_partner_A': -1.0})
        for aa in group:
            close_contact[idx[f'wt_{aa}']] += 100.0
            close_contact[idx[f'mut_{aa}']] -= 100.0
        hinge(close_contact, coefficient, -96.5)

    return {
        'W0': np.zeros((1, n), dtype=np.float64),
        # Supplied median is a robust prior for unmodelled mutation effects.
        'b': np.array([0.27], dtype=np.float64),
        'W1': np.stack(rows), 'b1': np.array(offsets, dtype=np.float64),
        'W2': np.array([coefficients], dtype=np.float64),
    }
