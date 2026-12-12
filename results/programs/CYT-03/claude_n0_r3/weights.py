import numpy as np

# Hand-set detector of BCR/FcR cross-linking (30 min) from 14 phospho-markers (asinh(v/5) scale).
#
# Biology used:
#  - Cross-linking surface Ig on B cells fires Syk -> BLNK/Btk -> PLCg2 -> Ras/Erk, PI3K -> Akt -> mTOR -> S6,
#    plus p38 and NF-kB. In this data set the strongest, best-known response is pS6 in B cells, followed by
#    pPlcg2, pErk, pAkt (and p38). The pSlp76 antibody cross-reacts with BLNK and pZap70 (Y319) with Syk (Y352),
#    so both carry a weaker B-cell signal. Fc receptor engagement on monocytes adds p38/Erk/S6 signal.
#  - T and NK cells (most of the PBMCs) do not respond; Stat, Lat and SHP2 markers are not expected to move in
#    30 min of Ig cross-linking, so they get no weight. pBtk/pNFkB are uncertain in direction -> ~0 weight.
#  - Every cell carries its sample's label, so only responding cells (B cells, some myeloid) can be ranked
#    above the reference; the model scores "unusually high pathway activity" with convex ReLU terms on the
#    responding markers and a conjunction unit that rewards several pathway nodes being high together.


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    D = len(features)
    pos = classes.index('BCR-XL')
    neg = 1 - pos

    # Linear score (weak, monotone evidence).
    lin = {'pS6': 0.5, 'pPlcg2': 0.45, 'pErk': 0.4, 'pAkt': 0.3, 'pp38': 0.2,
           'pSlp76': 0.2, 'pZap70': 0.15, 'pNFkB': 0.05}
    w_lin = np.zeros(D)
    for m, w in lin.items():
        w_lin[idx[m]] = w

    # Hidden ReLU units: (dict of input weights, bias, output weight on the score).
    units = [
        ({'pS6': 1.0}, -2.0, 0.6),
        ({'pS6': 1.0}, -3.5, 0.6),
        ({'pPlcg2': 1.0}, -1.0, 0.5),
        ({'pPlcg2': 1.0}, -2.0, 0.5),
        ({'pErk': 1.0}, -1.0, 0.5),
        ({'pErk': 1.0}, -2.0, 0.4),
        ({'pAkt': 1.0}, -2.0, 0.3),
        ({'pp38': 1.0}, -1.5, 0.3),
        ({'pSlp76': 1.0}, -1.5, 0.2),
        # Conjunction: several nodes of the BCR pathway high in the same cell.
        ({'pS6': 0.5, 'pPlcg2': 1.0, 'pErk': 1.0, 'pAkt': 0.5}, -4.0, 1.0),
        ({'pS6': 1.0, 'pPlcg2': 1.0}, -3.5, 0.6),
    ]
    H = len(units)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    w_out = np.zeros(H)
    for h, (ws, bias, wo) in enumerate(units):
        for m, w in ws.items():
            W1[h, idx[m]] = w
        b1[h] = bias
        w_out[h] = wo

    W0 = np.zeros((2, D))
    W0[pos] = 0.5 * w_lin
    W0[neg] = -0.5 * w_lin
    W2 = np.zeros((2, H))
    W2[pos] = 0.5 * w_out
    W2[neg] = -0.5 * w_out
    # Offset so that typical resting cells (all markers near the pooled median) score below 0.
    b = np.zeros(2)
    b[pos] = -0.5 * 1.6
    b[neg] = 0.5 * 1.6
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
