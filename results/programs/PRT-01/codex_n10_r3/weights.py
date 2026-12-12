import numpy as np


def build(features, classes):
    """Hand-set C18 residue contributions and piecewise physical corrections."""
    idx = {name: i for i, name in enumerate(features)}
    residue = {
        'A': 1.10, 'C': 0.04, 'D': 0.15, 'E': 0.95,
        'F': 10.90, 'G': -0.35, 'H': -4.50, 'I': 8.00,
        'K': -4.50, 'L': 9.30, 'M': 6.20, 'N': -0.85,
        'P': 2.10, 'Q': -0.40, 'R': -5.50, 'S': -0.15,
        'T': 0.65, 'V': 5.00, 'W': 12.25, 'Y': 4.85,
    }
    score = np.zeros(len(features), dtype=float)
    for aa, value in residue.items():
        score[idx['n_' + aa]] = value
        # The charged N terminus weakens retention by a nearby hydrophobe.
        score[idx['nterm_' + aa]] = -0.40 * max(value, 0.0)
        score[idx['cterm_' + aa]] = -0.08 * max(value, 0.0)

    w0 = 0.95 * score
    rows, biases, outputs = [], [], []

    def hinge(vector, threshold, coefficient):
        rows.append(vector.copy())
        biases.append(-threshold)
        outputs.append(coefficient)

    # A gradient compresses differences among strongly retained peptides.
    hinge(score, 20.0, -0.20)
    hinge(score, 40.0, -0.15)
    hinge(score, 60.0, -0.15)
    # Finite elution window: little extra selectivity at either extreme.
    hinge(-score, -5.0, 0.65)
    hinge(-score, 5.0, 0.30)
    hinge(score, 70.0, -0.45)
    length = np.zeros(len(features))
    length[idx['length']] = 1.0
    hinge(length, 20.0, -0.85)
    hinge(-length, -8.0, -0.70)
    basic = np.zeros(len(features))
    basic[idx['n_basic']] = 1.0
    hinge(basic, 2.0, -1.0)
    return {
        'W0': w0[None, :], 'b': np.array([12.0]),
        'W1': np.array(rows), 'b1': np.array(biases),
        'W2': np.array([outputs]),
    }
