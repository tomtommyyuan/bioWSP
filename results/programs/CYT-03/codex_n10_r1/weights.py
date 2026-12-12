import numpy as np


def build(features, classes):
    """Hand-written BCR/FcR signalling score; no data-dependent parameters."""
    markers = {
        'pNFkB', 'pp38', 'pStat5', 'pAkt', 'pStat1', 'pSHP2', 'pZap70',
        'pStat3', 'pSlp76', 'pBtk', 'pPlcg2', 'pErk', 'pLat', 'pS6',
    }
    # Contrast sustained downstream activity with non-STAT panel markers.
    # Equal subtraction cancels a shared additive staining/background offset.
    endpoints = {'pErk': 1.00, 'pS6': 1.00, 'pAkt': 0.25}
    excluded = {'pStat1', 'pStat3', 'pStat5'}
    reference_count = len(markers) - len(endpoints) - len(excluded)
    background_weight = -sum(endpoints.values()) / reference_count
    marker_weights = {
        name: (0.00 if name in excluded else endpoints.get(name, background_weight))
        for name in markers
    }
    if len(features) != 14 or set(features) != set(marker_weights):
        raise ValueError('Expected the 14 specified phospho-protein markers')
    if len(classes) != 2 or set(classes) != {'Reference', 'BCR-XL'}:
        raise ValueError('Expected Reference and BCR-XL classes')
    target = classes.index('BCR-XL')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    coefficients = np.array([marker_weights[name] for name in features])
    W0[target] = coefficients
    b = np.zeros(2, dtype=np.float64)
    b[target] = -0.50
    # Equal mixture of mean branch activity and the weaker branch:
    # E + S - 0.5*abs(E-S) = 0.5*(E+S) + min(E,S).
    W1 = np.zeros((2, len(features)), dtype=np.float64)
    W1[0, features.index('pErk')] = 1.00
    W1[0, features.index('pS6')] = -1.00
    W1[1] = -W1[0]
    b1 = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, 2), dtype=np.float64)
    W2[target] = -0.50
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
