import numpy as np


def build(features, classes):
    """Hand-specified chromatin evidence and CTCF core sequence preferences."""
    idx = {name: i for i, name in enumerate(features)}
    occupied = classes.index('occupied')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[occupied] = -5.0
    hidden, offsets, outputs = [], [], []

    def hinge(terms, offset, strength):
        row = np.zeros(len(features), dtype=np.float64)
        for name, weight in terms.items():
            row[idx[name]] = weight
        hidden.append(row)
        offsets.append(offset)
        outputs.append(strength)

    for name, strength, cap in (
        ('dnase_motif', 0.5, 2.0),
        ('dnase_1kb', -1.0, 1.5),
    ):
        W0[occupied, idx[name]] = strength
        hinge({name: 1.0}, -cap, -strength)
    # Accessibility is most informative at its low end; additional signal
    # in an already open region has diminishing evidence for CTCF itself.
    W0[occupied, idx['dnase_100bp']] = 6.0
    hinge({'dnase_100bp': 1.0}, -0.5, -3.0)
    hinge({'dnase_100bp': 1.0}, -1.5, -2.5)
    hinge({'dnase_100bp': 1.0}, -3.0, -0.5)
    W0[occupied, idx['dnase_peak']] = 2.0
    W0[occupied, idx['dnase_peak_distance']] = -0.7

    # Approximate familiar CTCF core CCACCAGGGGGCGC. These deliberately
    # rounded biological preferences are specified by hand, not estimated.
    # Columns are A,C,G,T; the variable central positions admit R and K.
    core = np.array([
        [0.06, 0.87, 0.03, 0.04],
        [0.01, 0.97, 0.01, 0.01],
        [0.81, 0.02, 0.07, 0.10],
        [0.04, 0.58, 0.36, 0.02],
        [0.12, 0.47, 0.05, 0.36],
        [0.93, 0.02, 0.03, 0.02],
        [0.01, 0.01, 0.97, 0.01],
        [0.36, 0.01, 0.62, 0.01],
        [0.06, 0.02, 0.55, 0.37],
        [0.01, 0.01, 0.97, 0.01],
        [0.06, 0.01, 0.85, 0.08],
        [0.11, 0.80, 0.01, 0.08],
        [0.41, 0.02, 0.55, 0.02],
        [0.09, 0.53, 0.34, 0.04],
    ])
    motif = np.vstack((
        [[0.10, 0.32, 0.08, 0.50],
         [0.18, 0.16, 0.45, 0.21],
         [0.31, 0.05, 0.49, 0.15]],
        core,
        [[0.13, 0.35, 0.08, 0.44],
         [0.44, 0.20, 0.29, 0.07]],
    ))
    losses = np.log(motif / motif.max(axis=1, keepdims=True))
    # A thresholded log-affinity reward; scanning avoids relying on the
    # exact padding and reporting orientation of the named motif library.
    for matrix in (losses, losses[::-1, ::-1]):
        for start in range(-13, -6):
            terms = {
                f'pos_{start + j}_{base}': float(matrix[j, k])
                for j in range(len(motif)) for k, base in enumerate('ACGT')
            }
            hinge(terms, 14.0, 1.25)
            # Retain one quarter of the sequence reward when accessibility
            # is too weak to support the full affinity-based contribution.
            gated_terms = dict(terms)
            gated_terms['dnase_100bp'] = -4.0
            gated_terms['dnase_peak'] = -4.0
            hinge(gated_terms, 12.0, -0.75 * 1.25)

    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[occupied] = outputs
    return dict(W0=W0, b=b, W1=np.array(hidden), b1=np.array(offsets), W2=W2)
