import numpy as np


def build(features, classes):
    """Hand-written relative and absolute EEG amplitude/activity score."""
    idx = {name: i for i, name in enumerate(features)}
    ictal = classes.index('ictal')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    coefficients = {
        'line_length_mean_rel_db': 0.40,
        'line_length_max_rel_db': 0.15,
        'rms_mean_rel_db': 0.30,
        'rms_max_rel_db': 0.15,
        'line_length_mean_db': 0.15,
        'rms_mean_db': 0.10,
    }
    for name, value in coefficients.items():
        W0[ictal, idx[name]] = value
    b[ictal] = -21.0
    rows, biases, gains = [], [], []

    def hinge(terms, offset, gain):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(offset)
        gains.append(gain)

    # Limit the contribution of severe excursions and unusually large signals.
    for name, value in coefficients.items():
        if name.endswith('_rel_db'):
            cap = 12.0 if '_max_' in name else 8.0
            hinge({name: 1.0}, -cap, -value)
    hinge({'rms_mean_db': 1.0}, -42.0, -1.0)
    hinge({'line_length_mean_db': 1.0}, -83.0, -0.8)
    # Extreme channel imbalance is more consistent with a bad electrode.
    hinge({'rms_max_db': 1.0, 'rms_mean_db': -1.0}, -12.0, -0.4)
    hinge({'line_length_max_db': 1.0, 'line_length_mean_db': -1.0}, -12.0, -0.3)
    # Only penalize the extreme fast, broadband end of the spectrum.
    hinge({'mobility_mean_hz': 1.0}, -15.0, -0.4)
    hinge({'entropy_mean': 1.0}, -0.85, -12.0)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[ictal] = gains
    return {'W0': W0, 'b': b, 'W1': np.asarray(rows),
            'b1': np.asarray(biases), 'W2': W2}
