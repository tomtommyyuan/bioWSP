import numpy as np


def build(features, classes):
    """Hand-set detector of BCR/FcR cross-linking from phospho-protein levels (asinh(v/5) scale).

    Score = logit[BCR-XL] - logit[Reference]. All weights sit in the BCR-XL row; the Reference row is zero.
    Rationale: cross-linking activates the BCR proximal cascade in B cells (Syk -> Btk/BLNK -> PLCg2 -> Ras/Erk,
    p38, PI3K/Akt -> mTOR/S6K -> S6) and FcR-driven signalling in myeloid cells. pS6 is the strongest and most
    consistent readout of this stimulation in this data set, followed by pPlcg2, pErk, pp38 and pAkt.
    T and NK cells (the majority) barely respond, so the score should be driven by high, co-occurring
    activation-marker levels (hinge units), with small linear terms for graded ranking.
    """
    idx = {m: i for i, m in enumerate(features)}
    pos = classes.index("BCR-XL")
    D = len(features)

    W0 = np.zeros((2, D))
    b = np.zeros(2)

    linear = {
        "pS6": 0.6,
        "pPlcg2": 0.4,
        "pErk": 0.3,
        "pp38": 0.2,
        "pAkt": 0.2,
        "pZap70": 0.1,   # anti-Zap70 Y319 cross-reacts with Syk Y352, phosphorylated after BCR ligation
        "pBtk": 0.05,
        "pNFkB": 0.05,
    }
    for m, w in linear.items():
        W0[pos, idx[m]] = w
    b[pos] = -1.0  # rough offset so that only clearly activated cells score > 0

    # Hidden hinge units: (weights over markers, bias, output weight)
    units = [
        ({"pS6": 1.0}, -2.0, 1.0),                                    # pS6 clearly above basal
        ({"pS6": 1.0}, -3.0, 0.6),                                    # pS6 strongly induced
        ({"pS6": 0.5, "pPlcg2": 0.5, "pErk": 0.3, "pp38": 0.2, "pAkt": 0.2}, -2.0, 0.8),  # joint B-cell response
        ({"pPlcg2": 1.0}, -1.5, 0.4),                                 # PLCg2 phosphorylation (BCR-specific)
    ]
    H = len(units)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ws, bias, out) in enumerate(units):
        for m, w in ws.items():
            W1[h, idx[m]] = w
        b1[h] = bias
        W2[pos, h] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
