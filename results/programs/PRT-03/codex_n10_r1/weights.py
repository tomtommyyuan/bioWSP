"""Hand-set HCD fragment-intensity rules; no training or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    hidden, biases, output = [], [], []

    def add_linear(terms):
        for name, value in terms.items():
            linear[idx[name]] += value

    def hinge(terms, bias, amplitude):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        biases.append(bias)
        output.append(amplitude)

    add_linear({
        'ion_is_b': 0.20,
        'ion_is_y': 0.28,
        'frag_charge_is_2': -0.10, 'frag_charge_is_3': -0.22,
        'frag_n_R': 0.200, 'frag_n_K': 0.090, 'frag_n_H': 0.080,
        'rest_n_R': -0.100, 'rest_n_H': -0.020,
        'frag_n_acidic': -0.012,
    })
    # Local bond propensities: proline's N-terminal bond is especially labile.
    nside = dict(zip('ACDEFGHIKLMNPQRSTVWY', [
        0.015, -0.020, 0.180, 0.090, 0.180, -0.080, 0.250,
        0.150, -0.080, 0.160, 0.100, -0.050, -0.600, -0.040,
        -0.100, -0.100, -0.080, 0.120, 0.200, 0.200,
    ]))
    cside = dict(zip('ACDEFGHIKLMNPQRSTVWY', [
        -0.010, 0.000, -0.035, -0.025, 0.020, 0.100, -0.100,
        -0.040, -0.055, -0.030, 0.000, 0.035, 0.300, 0.025,
        -0.080, 0.055, 0.015, -0.055, 0.035, 0.025,
    ]))
    add_linear({'nside_' + aa: value for aa, value in nside.items()})
    add_linear({'cside_' + aa: value for aa, value in cside.items()})

    # Charge sharing is shifted toward long fragments and basic side chains.
    excess = {
        'frag_charge_is_1': 1.0, 'frag_charge_is_2': 2.0,
        'frag_charge_is_3': 3.0, 'precursor_charge': -0.43,
        'frag_rel_length': -0.90, 'ion_is_y': -0.05,
        'frag_n_R': -0.28, 'frag_n_K': -0.16, 'frag_n_H': -0.13,
        'rest_n_R': 0.18, 'rest_n_K': 0.10, 'rest_n_H': 0.075,
    }
    hinge(excess, 0.40, -0.80)
    hinge({name: -value for name, value in excess.items()}, -0.55, -0.70)
    # Keeping all precursor charges is possible if the other piece is neutral.
    hinge({'frag_charge_is_2': 2.0, 'frag_charge_is_3': 3.0,
           'precursor_charge': -1.0}, 1.0, -0.65)
    # A basic complementary fragment competes particularly strongly for charge.
    all_charge = {'frag_charge_is_2': 80.0, 'frag_charge_is_3': 120.0,
                  'precursor_charge': -40.0,
                  'rest_n_R': 1.0, 'rest_n_K': 1.0, 'rest_n_H': 0.5}
    hinge(all_charge, 0.0, -0.25)
    hinge(all_charge, -1.0, 0.25)
    # Very short products cannot readily accommodate multiple charges.
    hinge({'frag_charge_is_2': 5.0,
           'frag_charge_is_3': 7.5, 'frag_length': -1.0}, -0.5, -0.30)
    hinge({'frag_charge_is_1': 1.0, 'frag_charge_is_2': 2.0,
           'frag_charge_is_3': 3.0, 'frag_n_R': -1.0,
           'frag_n_K': -1.0, 'frag_n_H': -1.0,
           'frag_length': -0.15}, -0.5, -0.22)

    # Low-mass products and nearly intact products are usually less prominent.
    hinge({'frag_mz': -1.0}, 150.0, -0.0040)
    hinge({'frag_mz': 1.0}, -900.0, -0.00035)
    # Medium-mass y products balance further fragmentation and ion transmission.
    for threshold, amplitude in [(250.0, 0.002), (450.0, -0.002),
                                 (850.0, -0.4 / 450.0),
                                 (1300.0, 0.4 / 450.0)]:
        hinge({'frag_mz': 1.0, 'ion_is_b': -10000.0},
              -threshold, amplitude)
    hinge({'frag_rel_length': 1.0}, -0.72, -0.80)
    hinge({'frag_length': -1.0}, 3.0, -0.10)
    hinge({'frag_length': 1.0, 'peptide_length': -1.0}, 3.0, -0.18)
    # Ordinary b1 ions are not stable; b2 can form a stable cyclic product.
    hinge({'frag_length': -1.0, 'ion_is_y': -30.0}, 2.0, -1.2)
    hinge({'frag_length': -1.0, 'ion_is_y': -30.0}, 3.0, 0.18)
    hinge({'frag_length': -1.0, 'ion_is_y': -30.0}, 2.0, -0.36)
    hinge({'frag_length': -1.0, 'ion_is_y': -30.0}, 1.0, 0.18)
    # Secondary fragmentation depletes long singly charged b products.
    hinge({'frag_length': 1.0, 'ion_is_y': -30.0,
           'frag_charge_is_2': -30.0, 'frag_charge_is_3': -30.0},
          -5.0, -0.055)
    # Saturate the general benefit of extra basic residues.
    for aa, strength in [('R', 0.200), ('K', 0.090), ('H', 0.080)]:
        hinge({'frag_n_' + aa: 1.0}, -1.0, -strength)

    # Proline cleavage is most useful when the y product can retain charge.
    # Three hinges give a triangular charge-compatibility bonus, gated by P/y.
    proline = {name: -0.80 * value for name, value in excess.items()}
    proline['cside_P'] = 30.0
    proline['ion_is_y'] += 30.0
    for offset, amplitude in [(1.0, 1.40), (0.0, -2.80), (-1.0, 1.40)]:
        hinge(proline, -60.0 - 0.80 * 0.40 + offset, amplitude)

    # Hydrophobic neighbors strengthen the proline cleavage preference.
    hydrophobic_proline = {'cside_P': 1.0, 'ion_is_y': 1.0}
    hydrophobic_proline.update({'nside_' + aa: 1.0 for aa in 'AILVFWY'})
    hinge(hydrophobic_proline, -2.0, 0.50)
    hinge({'nside_P': 1.0, 'ion_is_y': 1.0}, -1.0, -0.25)
    # Histidine on the b side can stabilize the charged cleavage product.
    hinge({'nside_H': 1.0, 'ion_is_b': 1.0,
           'frag_charge_is_1': 1.0}, -2.0, 0.20)

    # The terminal arginine y1 product has a strongly charge-binding side chain.
    hinge({'frag_length': -1.0, 'ion_is_y': 30.0,
           'cterm_is_R': 30.0}, -58.0, 0.15)

    # With protons sequestered by arginine, acidic side chains promote cleavage.
    # The difference of hinges caps each conditional bonus.
    for aa, amplitude in [('D', 0.60), ('E', 0.25)]:
        acidic = {'nside_' + aa: 30.0, 'frag_n_R': 1.0,
                  'rest_n_R': 1.0, 'precursor_charge': -1.0}
        hinge(acidic, -29.0, amplitude)
        hinge(acidic, -30.0, -amplitude)

    # A low-charge arginine-terminated precursor also favors acidic cleavage.
    for aa, amplitude in [('D', 0.25), ('E', 0.10)]:
        acidic = {'nside_' + aa: 10.0, 'cterm_is_R': 10.0,
                  'precursor_charge': -1.0}
        hinge(acidic, -17.0, amplitude)
        hinge(acidic, -18.0, -amplitude)

    # A terminal arginine favors charge retention by y ions over b ions.
    hinge({'cterm_is_R': 1.0, 'ion_is_y': 1.0}, -1.0, 0.12)
    hinge({'cterm_is_R': 1.0, 'ion_is_b': 1.0}, -1.0, -0.10)
    # Proline enhancement weakens when arginines sequester all the protons.
    immobile_proline = {'cside_P': 30.0, 'ion_is_y': 30.0,
                       'frag_n_R': 1.0, 'rest_n_R': 1.0,
                       'precursor_charge': -1.0}
    hinge(immobile_proline, -59.0, -0.40)
    hinge(immobile_proline, -60.0, 0.40)

    return {
        'W0': linear.reshape(1, -1), 'b': np.array([0.40]),
        'W1': np.array(hidden), 'b1': np.array(biases),
        'W2': np.array([output]),
    }
