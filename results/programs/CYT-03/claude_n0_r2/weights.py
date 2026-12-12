import numpy as np

# Hand-set detector of BCR/FcR cross-linking (30 min) from 14 phospho markers (asinh(v/5) scale).
#
# Biology used:
#  - BCR cross-linking -> Lyn/Syk -> Btk -> PLCg2 (strong, proximal), BLNK (read by the pSlp76
#    antibody), Syk (cross-read by the pZap70 Y319/Syk Y352 antibody), then Ras/Erk, PI3K/Akt,
#    and by 30 min mTOR/RSK -> ribosomal S6 (the largest, most robust shift in this dataset),
#    plus milder p38 / NF-kB / SHP2 phosphorylation.
#  - FcR cross-linking on monocytes/DCs uses the same Syk/PLCg2/Erk/S6 axis.
#  - STAT markers are cytokine read-outs, not expected to move in 30 min of BCR-XL -> weight 0.
#  - pLat is T-cell specific -> weight 0 (only adds baseline cell-type noise).
# Non-responding cells (most T/NK cells) have the same distribution in both samples, so the score
# only needs to push responders above them: weights concentrate on the strongest read-outs.

LINEAR = {
    "pS6": 1.00,
    "pPlcg2": 0.80,
    "pErk": 0.55,
    "pAkt": 0.45,
    "pZap70": 0.30,   # Syk cross-reactivity
    "pBtk": 0.20,
    "pSlp76": 0.20,   # BLNK cross-reactivity
    "pp38": 0.25,
    "pNFkB": 0.15,
    "pSHP2": 0.15,
    "pStat5": 0.0,
    "pStat1": 0.0,
    "pStat3": 0.0,
    "pLat": 0.0,
}

# Conjunction units: fire only when several BCR read-outs are high together (responding cell),
# which a single high baseline marker (e.g. pS6 in resting monocytes) rarely achieves.
HIDDEN = [
    ({"pS6": 1.0, "pPlcg2": 1.5, "pErk": 1.0}, 4.0, 0.8),
    ({"pPlcg2": 1.0, "pZap70": 0.7, "pBtk": 0.5, "pSlp76": 0.5}, 2.0, 0.6),
    ({"pS6": 1.0, "pAkt": 1.0, "pErk": 0.7}, 3.5, 0.5),
]


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    pos = classes.index("BCR-XL")
    neg = 1 - pos
    d = len(features)

    w = np.zeros(d)
    for m, v in LINEAR.items():
        if m in idx:
            w[idx[m]] = v

    W0 = np.zeros((2, d))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    # threshold: typical cell sits near ~0.3-0.6 per weighted marker; put the cut a bit above
    # the bulk so roughly half or fewer are called positive.
    bias = -0.6 * w.sum()
    b = np.zeros(2)
    b[pos] = bias / 2
    b[neg] = -bias / 2

    H = len(HIDDEN)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ws, t, out) in enumerate(HIDDEN):
        for m, v in ws.items():
            W1[h, idx[m]] = v
        b1[h] = -t
        W2[pos, h] = out / 2
        W2[neg, h] = -out / 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
