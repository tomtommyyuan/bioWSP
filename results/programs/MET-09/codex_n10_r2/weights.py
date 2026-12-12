import numpy as np


def build(features, classes):
    """Hand-written circulating-depletion hypothesis; no fitted parameters."""
    coefficients = {
        'Taurine': 0.0,
        'Azelaic acid': 0.0,
        'Phenylacetylglutamine': 0.0,
        'Traumatic acid': -1.0,
        '9,12,13-TODEA': -1.0,
        '12-HETE': -1.0,
        'Monoethylhexyl phthalic acid': 0.0,
        'Hypoxanthine': 0.0,
        'Sphingosine': 0.0,
        "5'-Methylthioadenosine": 0.0,
        'Glycyl-Phenylalanine': 0.0,
        'Niacinamide': 0.0,
    }
    w = np.array([coefficients[f] for f in features], dtype=np.float64)
    positive = classes.index('early_gastric_cancer')
    negative = classes.index('other')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[positive] = 0.5 * w
    W0[negative] = -0.5 * w
    # A fixed 1.5-SD cap limits the influence of severe disease and outliers.
    W1 = np.concatenate([np.eye(len(features)), -np.eye(len(features))])
    b1 = np.full(2 * len(features), -1.5, dtype=np.float64)
    correction = np.concatenate([-w, w])
    W2 = np.zeros((len(classes), 2 * len(features)), dtype=np.float64)
    W2[positive] = 0.5 * correction
    W2[negative] = -0.5 * correction
    return {'W0': W0, 'b': np.zeros(len(classes), dtype=np.float64),
            'W1': W1, 'b1': b1, 'W2': W2}
