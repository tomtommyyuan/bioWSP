import numpy as np

# Hand-set linear detector of BCR/FcR cross-linking (Bodenmiller BCR_XL, 30 min).
# score = logits[BCR-XL] - logits[Reference] = sum_m w[m] * x[m] + bias
#
# Up in the cross-linked sample: pS6 (mTOR/S6K + Erk-RSK readout, strongest 30-min
# response of B cells and FcR-bearing myeloid cells), pPlcg2 (Syk/Btk substrate),
# pErk and pAkt (BCR/FcR downstream MAPK and PI3K arms).
# Down in the cross-linked sample, across cell types: pBtk, pNFkB, pp38 and,
# weakly, the Stat epitopes.
# Weights are expressed in asinh units and left unnormalised (only the ranking matters).
WEIGHTS = {
    'pS6': 0.5,
    'pPlcg2': 0.2,
    'pErk': 0.2,
    'pAkt': 0.2,
    'pBtk': -0.8,
    'pNFkB': -0.7,
    'pp38': -0.5,
    'pStat1': -0.2,
    'pStat3': -0.2,
    'pStat5': -0.2,
    # pZap70, pSlp76, pLat, pSHP2: T/NK-cell ITAM adaptors / phosphatase, no weight.
}
BIAS = 0.3  # shifts the score-0 threshold only; does not affect ranking (AUROC)


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    pos = classes.index('BCR-XL')
    neg = classes.index('Reference')
    W0 = np.zeros((2, len(features)))
    for m, w in WEIGHTS.items():
        W0[pos, idx[m]] = w / 2
        W0[neg, idx[m]] = -w / 2
    b = np.zeros(2)
    b[pos] = BIAS / 2
    b[neg] = -BIAS / 2
    return {'W0': W0, 'b': b}
