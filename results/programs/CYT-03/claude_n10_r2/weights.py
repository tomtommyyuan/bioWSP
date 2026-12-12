import numpy as np

# Linear detector of BCR/FcR cross-linking (30 min) from 14 asinh-transformed phospho signals.
# score = logits[BCR-XL] - logits[Reference] = w . x + bias
WEIGHTS = {
    'pBtk': -1.0,   # pBtk signal drops in cross-linked samples (seen across cells, not only B cells)
    'pS6': 0.5,     # mTOR/S6K output of BCR and Fc-receptor signalling, sustained at 30 min
    'pPlcg2': 0.2,  # proximal BCR signalosome (Syk/Btk -> PLCgamma2)
    'pErk': 0.2,    # Ras/MAPK downstream of BCR / FcR
}
BIAS = -1.5


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    pos = classes.index('BCR-XL')
    W0 = np.zeros((2, len(features)))
    for m, v in WEIGHTS.items():
        W0[pos, idx[m]] = v
    b = np.zeros(2)
    b[pos] = BIAS
    return {'W0': W0, 'b': b}
