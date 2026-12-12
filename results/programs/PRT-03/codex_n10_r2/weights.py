"""Hand-specified HCD fragment-ion intensity model; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    hidden, biases, output = [], [], []

    def unit(coefs, bias, weight, series=None, charge=None):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefs.items():
            row[idx[name]] += value
        # The large constants select a series and charge over physical inputs.
        if series is not None:
            row[idx['ion_is_' + series]] += 1000.0
            bias -= 1000.0
        if charge is not None:
            row[idx['frag_charge_is_' + str(charge)]] += 1000.0
            bias -= 1000.0
        hidden.append(row)
        biases.append(bias)
        output.append(weight)

    def profile(series, charge, knots, slopes, shift=None):
        # Continuous piecewise-linear size envelope, zero outside its support.
        coefs = {'frag_length': 1.0}
        if shift:
            coefs.update(shift)
        previous = 0.0
        for knot, slope in zip(knots, slopes):
            unit(coefs, -knot, slope - previous, series, charge)
            previous = slope

    # Singly charged y ions dominate tryptic HCD spectra. b ions are weaker
    # and favor shorter fragments. Higher charges favor longer fragments.
    profile('y', 1, [3.4, 6.9, 9.9, 23.4], [0.20, 0.0, -0.70 / 13.5, 0.0],
            {'precursor_charge': 1.2})
    profile('b', 1, [1.0, 2.0, 4.0, 13.0], [0.30, 0.0, -0.30 / 9, 0.0])
    profile('y', 2, [3.5, 9.0, 15.0, 31.0], [0.10, 0.0, -0.55 / 16, 0.0])
    profile('b', 2, [4.0, 9.0, 13.0, 29.0], [0.045, 0.0, -0.225 / 16, 0.0])
    profile('y', 3, [7.0, 15.0, 22.0, 38.0], [0.04, 0.0, -0.32 / 16, 0.0])
    profile('b', 3, [8.0, 16.0, 22.0, 38.0], [0.018, 0.0, -0.144 / 16, 0.0])

    # Complementary fragments generally each retain at least one proton.
    unit({'precursor_charge': -1.0, 'frag_charge_is_2': 1.0,
          'frag_charge_is_3': 2.0}, 2.0, -0.48)

    # Charge partition follows fragment size as well as the basic side chains.
    # Too many protons on a small fragment, or too few on a large basic one,
    # makes a charge state unlikely.
    partition = {'frag_charge_is_1': 1.0, 'frag_charge_is_2': 2.0,
                 'frag_charge_is_3': 3.0, 'frag_rel_length': -1.15,
                 'precursor_charge': -0.30, 'frag_n_R': -0.34,
                 'frag_n_K': -0.20, 'frag_n_H': -0.12}
    unit(partition, 0.0, -0.34)
    unit({name: -value for name, value in partition.items()}, -0.75, -0.32)

    # Suppress poorly retained b-ion charge when the complementary part
    # contains the strongest proton-binding groups.
    unit({'rest_n_R': 0.18, 'rest_n_K': 0.08, 'rest_n_H': 0.05,
          'frag_n_R': -0.25, 'frag_n_K': -0.15, 'frag_n_H': -0.10,
          'precursor_charge': -0.12}, 0.20, -1.0, 'b')

    # Internal basic sites can retain a proton on an N-terminal fragment.
    unit({'frag_n_R': 0.30, 'frag_n_K': 0.12, 'frag_n_H': 0.10,
          'precursor_charge': -0.06}, 0.10, 1.0, 'b', 1)
    unit({'rest_n_R': 0.20, 'rest_n_K': 0.08, 'rest_n_H': 0.05,
          'frag_n_R': -0.05, 'precursor_charge': -0.12}, 0.17, -1.0, 'y', 1)

    # Cleavage N-terminal to proline is especially favorable. These broad
    # windows localize the enhancement to plausible fragment charge/size.
    def motif_window(series, charge, motif, strength, start, peak, end):
        coefs = {'frag_length': 1.0, motif: 100.0}
        if series == 'y' and charge == 1:
            coefs['precursor_charge'] = 1.2
            start, peak, end = start + 2.4, peak + 2.4, end + 2.4
        up = strength / (peak - start)
        down = strength / (end - peak)
        unit(coefs, -100.0 - start, up, series, charge)
        unit(coefs, -100.0 - peak, -up - down, series, charge)
        unit(coefs, -100.0 - end, down, series, charge)

    motif_window('y', 1, 'cside_P', 1.40, 0.0, 5.0, 20.0)
    motif_window('b', 1, 'cside_P', 0.50, 1.0, 4.0, 16.0)
    motif_window('y', 2, 'cside_P', 1.10, 4.0, 11.0, 30.0)
    motif_window('b', 2, 'cside_P', 0.40, 4.0, 10.0, 28.0)
    motif_window('y', 3, 'cside_P', 0.35, 8.0, 18.0, 35.0)
    # Favorable cleavage still needs a plausible allocation of protons.
    proline_partition = dict(partition)
    proline_partition['cside_P'] = 10.0
    unit(proline_partition, -10.0, -0.30)
    proline_partition = {name: -value for name, value in partition.items()}
    proline_partition['cside_P'] = 10.0
    unit(proline_partition, -10.75, -0.35)
    # The unfavorable post-proline context tempers the PP cleavage motif.
    unit({'nside_P': 1.0, 'cside_P': 1.0}, -1.0, -0.80)

    # Cleavage immediately after proline is inhibited. Acid-directed cleavage
    # and hydrophobic residues on the N side give smaller preferences.
    w0[0, idx['nside_P']] = -0.28
    unit({'nside_P': 1.0}, 0.0, -0.20, 'y', 1)
    local_preferences = {'D': 0.25, 'E': 0.08, 'F': 0.08, 'Y': 0.08,
                         'W': 0.08, 'L': 0.06, 'I': 0.035, 'V': 0.025,
                         'H': 0.10, 'R': -0.06, 'K': -0.04,
                         'G': -0.07, 'S': -0.015}
    for residue, value in local_preferences.items():
        w0[0, idx['nside_' + residue]] = value
    w0[0, idx['cside_G']] = 0.08
    w0[0, idx['cside_D']] = -0.035
    w0[0, idx['cside_E']] = -0.025
    # Minor cleavage preferences should not overwhelm weaker ion channels.
    positive_preferences = {'nside_' + residue: value
                            for residue, value in local_preferences.items()
                            if value > 0}
    positive_preferences['cside_G'] = 0.08
    unit(positive_preferences, 0.0, -0.40, 'b')
    unit(positive_preferences, 0.0, -0.15, charge=2)
    unit(positive_preferences, 0.0, -0.40, charge=3)

    # Acid-directed pathways matter most when arginine sequesters protons.
    unit({'nside_D': 1.0, 'frag_n_R': 0.3, 'rest_n_R': 0.3,
          'precursor_charge': -0.3}, -0.5, 0.35)

    # Very small ions and extremely high m/z fragments are less observable.
    unit({'frag_mz': -0.01}, 1.2, -1.0)
    unit({'frag_mz': 0.001}, -1.05, -0.32)
    unit({'frag_length': -1.0}, 2.0, -0.80, 'b')
    unit({'frag_length': -1.0, 'cside_R': 3.0}, -1.0, 0.50, 'y', 1)
    unit({'frag_length': -1.0, 'cside_K': 3.0}, -1.0, 0.20, 'y', 1)

    return {'W0': w0, 'b': np.array([-0.015]),
            'W1': np.array(hidden), 'b1': np.array(biases),
            'W2': np.array([output])}
