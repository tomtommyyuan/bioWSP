import numpy as np


def build(features, classes):
    """Return deterministic, hand-set weights for the specified CyTOF panel.

    With s = x[pS6] and e = x[pErk], the stimulated-minus-reference
    score is s + 0.25*e + 0.5*min(s, e) - 0.25.
    Inputs are already asinh-transformed. No fitting or data access occurs.
    """
    # Sustained S6 signalling gets the largest weight at 30 minutes.
    # ERK supplies a smaller, complementary MAPK signal. Other markers
    # are unused; none is treated as evidence against stimulation.
    evidence = {
        'pNFkB': 0.0, 'pp38': 0.0, 'pStat5': 0.0,
        'pAkt': 0.0, 'pStat1': 0.0, 'pSHP2': 0.0,
        'pZap70': 0.0, 'pStat3': 0.0, 'pSlp76': 0.0,
        'pBtk': 0.0, 'pPlcg2': 0.0, 'pErk': 0.25,
        'pLat': 0.0, 'pS6': 1.5,
    }
    if set(features) != set(evidence) or len(features) != len(evidence):
        raise ValueError('Expected the fourteen specified phospho-proteins')
    if len(classes) != 2 or set(classes) != {'Reference', 'BCR-XL'}:
        raise ValueError('Expected Reference and BCR-XL classes')
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    target = classes.index('BCR-XL')
    w0[target] = [evidence[name] for name in features]
    b[target] = -0.25
    # min(s, e) = s - relu(s - e). This single unit rewards concordance
    # while keeping the score nondecreasing in both input markers.
    w1 = np.zeros((1, len(features)), dtype=np.float64)
    w1[0, features.index('pS6')] = 1.0
    w1[0, features.index('pErk')] = -1.0
    w2 = np.zeros((2, 1), dtype=np.float64)
    w2[target, 0] = -0.5
    return {'W0': w0, 'b': b, 'W1': w1,
            'b1': np.zeros(1, dtype=np.float64), 'W2': w2}
