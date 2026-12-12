"""Hand-specified HCD fragmentation priors; no fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    rows, offsets, outputs = [], [], []

    def lin(terms):
        for name, value in terms.items():
            linear[idx[name]] += value

    def hinge(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(offset)
        outputs.append(coefficient)

    # The terminal basic residue usually retains a charge, favouring y ions.
    lin({'frag_n_acidic': -0.015})

    # Residues immediately flanking the broken amide bond.
    nside = dict(A=0.00, C=-0.03, D=0.22, E=0.08, F=0.16,
                 G=-0.12, H=0.18, I=0.14, K=-0.08, L=0.16,
                 M=0.08, N=0.04, P=-0.50, Q=0.02, R=-0.14,
                 S=0.06, T=0.03, V=0.10, W=0.18, Y=0.20)
    cside = dict(A=0.00, C=-0.02, D=-0.08, E=-0.08, F=-0.04,
                 G=0.07, H=-0.07, I=-0.07, K=-0.10, L=-0.025,
                 M=0.00, N=0.01, P=0.00, Q=0.00, R=-0.10,
                 S=0.02, T=0.00, V=-0.06, W=-0.03, Y=-0.03)
    cleavage = {'nside_' + aa: value for aa, value in nside.items()}
    cleavage.update({'cside_' + aa: value for aa, value in cside.items()})

    # Aspartate-directed cleavage increases when arginine sequesters protons.
    hinge({'nside_D': 100, 'frag_n_R': 1, 'rest_n_R': 1,
           'precursor_charge': -1}, -99, 0.70)

    # Approximate preferred fragment charge, accounting for basic sites in
    # both products. The windows below allow several charge states to coexist.
    preferred = {'frag_rel_length': 0.64, 'precursor_charge': 0.48,
                 'frag_n_R': 0.28, 'frag_n_K': 0.20, 'frag_n_H': 0.10,
                 'rest_n_R': -0.22, 'rest_n_K': -0.12, 'rest_n_H': -0.06,
                 'ion_is_y': 0.06, 'ion_is_b': 0.30}
    preferred_offset = -0.48
    excess_charge = {name: -value for name, value in preferred.items()}
    for charge in (1, 2, 3):
        excess_charge['frag_charge_is_' + str(charge)] = charge
    deficient_charge = {name: -value for name, value in excess_charge.items()}
    # Charge partition is a distribution: the less-favoured charge state can
    # still occur. The wider right side allows singly charged products from
    # precursors with several mobile protons.
    def charge_window(precursor, ion_type, amplitude, left, right, proline=False):
        window = dict(deficient_charge)
        window['precursor_charge'] = 100
        window['frag_rel_length'] = 0.64 + 0.72 * (precursor - 2)
        window[ion_type] = window.get(ion_type, 0) + 1000
        center = 0.48 + 0.12 * (precursor - 2) - 100 * precursor - 1000
        if proline:
            window['cside_P'] = 1000
            center -= 1000 + 0.10
        rising, falling = dict(window), dict(window)
        if not proline:
            # Residues change the height and width of the charge window.
            # This couples cleavage propensity to charge-compatible products.
            for name, value in cleavage.items():
                rising[name] = rising.get(name, 0) + left * value
                falling[name] = falling.get(name, 0) - right * value
        hinge(rising, center + left, amplitude / left)
        hinge(window, center, -amplitude * (1 / left + 1 / right))
        hinge(falling, center - right, amplitude / right)

    # A compact triangular function also gates the integer precursor charge.
    # Extra precursor protons partition in proportion to fragment length.
    for precursor in (1, 2, 3, 4, 5, 6):
        charge_window(precursor, 'ion_is_y', 1.0, 0.80, 1.60)
        charge_window(precursor, 'ion_is_b', 0.35, 0.85, 1.60)
    hinge(excess_charge, -preferred_offset - 0.5, -0.12)

    # Proline-directed cleavage is strong, but the product still has to retain
    # the specified charge. A triangular window expresses both requirements.
    for precursor in (2, 3, 4, 5):
        charge_window(precursor, 'ion_is_y', 2.00, 0.65, 1.0, proline=True)
    for ion_type, amplitude in [('ion_is_b', 0.35)]:
        window = dict(deficient_charge)
        window['cside_P'] = 100
        window[ion_type] = window.get(ion_type, 0) + 100
        center = preferred_offset - 0.10 - 200
        hinge(window, center + 0.65, amplitude / 0.65)
        hinge(window, center, -amplitude * (1 / 0.65 + 1))
        hinge(window, center - 1, amplitude)

    # End effects, low-mass products, and declining survival of very large ions.
    hinge({'frag_rel_length': 1}, -0.80, -1.40)
    hinge({'frag_length': -1, 'ion_is_b': -30}, 4, -0.11)
    hinge({'frag_length': 1, 'ion_is_y': -30}, -4, -0.025)
    hinge({'frag_mz': -1}, 170, -0.004)
    hinge({'frag_mz': 1}, -1100, -0.00065)
    hinge({'frag_mz': 1}, -1600, -0.00030)

    # Ordinary b1 is unstable; b2 is a favoured small cyclic product.
    hinge({'frag_length': -1, 'ion_is_y': -30}, 2, -0.95)
    hinge({'frag_length': -1, 'ion_is_y': -30}, 3, 0.15)
    hinge({'frag_length': -1, 'ion_is_y': -30}, 2, -0.30)

    # A lysine y1 is more prominent than an arginine y1 at this energy.
    hinge({'frag_length': -1, 'ion_is_b': -30, 'cterm_is_K': 5,
           'frag_charge_is_1': 5}, -8, 0.35)
    hinge({'frag_length': -1, 'ion_is_b': -30, 'cterm_is_R': 5,
           'frag_charge_is_1': 5}, -8, -0.25)

    assert len(rows) <= 64
    return {'W0': linear[None, :], 'b': np.zeros(1),
            'W1': np.asarray(rows), 'b1': np.asarray(offsets),
            'W2': np.asarray(outputs)[None, :]}
