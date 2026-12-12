"""Hand-set CTCF occupancy score; no fitting or external inputs."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError('Feature names must be unique')
    if len(classes) != 2 or set(classes) != {'not_occupied', 'occupied'}:
        raise ValueError('Expected the two occupancy classes')
    positive = list(classes).index('occupied')
    n = len(features)
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -4.60  # A heuristic decision threshold, not a fitted intercept.
    hidden_weights, hidden_biases, output_weights = [], [], []

    def vector(terms):
        v = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            v[idx[name]] = coefficient
        return v

    def linear(v, coefficient):
        W0[positive] += coefficient * v

    def hinge(v, threshold, coefficient):
        hidden_weights.append(v.copy())
        hidden_biases.append(-threshold)
        output_weights.append(coefficient)

    # Local accessibility is the main evidence. Most weight goes to the
    # 101-bp window, since an occupied motif can itself be protected from cuts.
    local = vector({'dnase_100bp': 0.75, 'dnase_motif': 0.25})
    linear(local, 7.0)
    for threshold, slope_change in (
        (0.15, -3.0), (0.50, -2.0), (1.50, -1.0), (3.00, -0.65)
    ):
        hinge(local, threshold, slope_change)

    # Broad accessibility supports occupancy, with a smaller, bounded effect.
    broad = vector({'dnase_1kb': 1.0})
    linear(broad, 1.20)
    for threshold, slope_change in ((0.25, -0.70), (1.0, -0.35), (3.0, -0.15)):
        hinge(broad, threshold, slope_change)

    linear(vector({'dnase_peak': 1.0}), 1.15)

    # Being near a peak is helpful even without overlap. Distance eventually
    # stops mattering: a precise ordering of remote closed sites is unreliable.
    distance = vector({'dnase_peak_distance': 1.0})
    linear(distance, -0.10)
    for threshold, slope_change in (
        (1.0, -0.25), (2.0, -0.40), (3.0, 0.25), (4.5, 0.50)
    ):
        hinge(distance, threshold, slope_change)

    # Prefer signal concentrated at the candidate over a broad nearby region.
    # This is 0.65 * clip(dnase_100bp - dnase_1kb, -1.25, 1.25).
    concentration = vector({'dnase_100bp': 1.0, 'dnase_1kb': -1.0})
    linear(concentration, 0.65)
    hinge(concentration, 1.25, -0.65)
    hinge(-concentration, 1.25, 0.65)

    # Aggregate DNase signal is only weak evidence of a footprint. Give a
    # small bonus for protection, capped at 0.1875 score units.
    protection = vector({'dnase_100bp': 1.0, 'dnase_motif': -1.0})
    hinge(protection, 0.10, 0.25)
    hinge(protection, 0.85, -0.25)

    # An approximate canonical CTCF core, CCACCAGGGGGCGCT. These are manually
    # specified preferences, NOT the unavailable HOCOMOCO matrix. Rows follow
    # the core, columns are A/C/G/T. Alternative purines and C/T preferences
    # encode the familiar degeneracy of the CTCF zinc-finger recognition site.
    preferences = np.array([
        [0.060, 0.870, 0.030, 0.040],
        [0.015, 0.970, 0.005, 0.010],
        [0.810, 0.020, 0.070, 0.100],
        [0.050, 0.570, 0.360, 0.020],
        [0.120, 0.470, 0.050, 0.360],
        [0.930, 0.020, 0.030, 0.020],
        [0.010, 0.010, 0.970, 0.010],
        [0.360, 0.015, 0.615, 0.010],
        [0.065, 0.015, 0.550, 0.370],
        [0.015, 0.005, 0.970, 0.010],
        [0.060, 0.010, 0.850, 0.080],
        [0.115, 0.800, 0.010, 0.075],
        [0.405, 0.020, 0.555, 0.020],
        [0.090, 0.530, 0.340, 0.040],
        [0.130, 0.355, 0.080, 0.435],
    ], dtype=np.float64)
    log_odds = np.log(preferences / 0.25)

    # All six placements of this 15-bp core within the 20-bp candidate.
    # The reverse complement guards against a different convention for the
    # supplied motif's orientation; the input itself is already strand-aligned.
    # Rectification suppresses poor matches. Each good match contributes
    # 0.32 * clip(log_odds_score - 7, 0, 6), at most 1.92 units.
    for matrix in (log_odds, log_odds[::-1, ::-1]):
        for start in range(-10, -4):
            v = np.zeros(n, dtype=np.float64)
            for position, row in enumerate(matrix):
                for base, coefficient in zip('ACGT', row):
                    v[idx[f'pos_{start + position}_{base}']] = coefficient
            hinge(v, 7.0, 0.32)
            hinge(v, 13.0, -0.32)

    W1 = np.stack(hidden_weights)
    b1 = np.array(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_weights)), dtype=np.float64)
    W2[positive] = output_weights
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
