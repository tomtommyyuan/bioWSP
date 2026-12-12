import numpy as np


def build(features, classes):
    """Hand-written CTCF accessibility and affinity model; no fitted parameters."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('occupied')
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, biases, outputs = [], [], []

    def vector(values):
        v = np.zeros(n, dtype=np.float64)
        for name, value in values.items():
            v[idx[name]] = value
        return v

    def hinge(v, threshold, coefficient):
        hidden.append(v.copy())
        biases.append(-threshold)
        outputs.append(coefficient)

    local = vector({'dnase_motif': 0.35, 'dnase_100bp': 0.65})
    W0[positive] = 5.0 * local + vector({
        'dnase_1kb': -0.55,
        'dnase_peak': 1.0,
        'dnase_peak_distance': -0.30,
    })
    b[positive] = -2.5
    # Diminishing returns prevent extremely open promoters dominating the rank.
    hinge(local, 0.6, -3.0)
    hinge(local, 1.6, -1.0)
    # A localized accessible element is more informative than broad openness.
    hinge(local - vector({'dnase_1kb': 1.0}), 0.0, 0.6)

    # Approximate core preference CCACCAGGGGGCGC, in A/C/G/T order.
    # Relative affinities, chosen from the known CTCF recognition pattern.
    # Log ratios make a mismatch at a highly specific base cost more.
    core = np.array([
        [0.06, 0.88, 0.03, 0.03],
        [0.01, 0.97, 0.01, 0.01],
        [0.82, 0.02, 0.07, 0.09],
        [0.05, 0.58, 0.36, 0.01],
        [0.12, 0.47, 0.05, 0.36],
        [0.93, 0.02, 0.03, 0.02],
        [0.01, 0.01, 0.97, 0.01],
        [0.36, 0.01, 0.62, 0.01],
        [0.06, 0.02, 0.55, 0.37],
        [0.02, 0.01, 0.96, 0.01],
        [0.06, 0.01, 0.85, 0.08],
        [0.12, 0.80, 0.01, 0.07],
        [0.41, 0.02, 0.55, 0.02],
        [0.09, 0.53, 0.34, 0.04],
    ])
    affinity = np.log(core / core.max(axis=1, keepdims=True))
    # Weak outer preferences of the usual 19-base CTCF motif. These use
    # log odds against a neutral base, so they can add or subtract evidence.
    outer = {
        -3: [0.10, 0.32, 0.08, 0.50],
        -2: [0.18, 0.16, 0.45, 0.21],
        -1: [0.31, 0.05, 0.49, 0.15],
        14: [0.13, 0.35, 0.08, 0.44],
        15: [0.44, 0.20, 0.29, 0.07],
    }
    # A 20-base motif can trim the weak ends of this core differently.
    # Both orientations and modest shifts avoid assuming its exact alignment.
    for reverse in [False, True]:
        table = affinity[::-1, ::-1] if reverse else affinity
        for start in range(-10, -3):
            v = np.zeros(n)
            for j, row in enumerate(table):
                for base, value in zip('ACGT', row):
                    v[idx[f'pos_{start + j}_{base}']] = value
            for j, probabilities in outer.items():
                offset = start + (13 - j if reverse else j)
                row = np.log(np.array(probabilities) / 0.25)
                if reverse:
                    row = row[::-1]
                for base, value in zip('ACGT', row):
                    v[idx[f'pos_{offset}_{base}']] = value
            # A motif's sequence is stronger evidence when a DNase peak
            # supports access to it; closed sites need a closer match.
            hinge(v + vector({'dnase_peak': 8.0}), -4.0, 0.75)

    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[positive] = outputs
    return dict(W0=W0, b=b, W1=np.array(hidden),
                b1=np.array(biases), W2=W2)
