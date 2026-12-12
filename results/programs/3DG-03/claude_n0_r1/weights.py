import numpy as np


def build(features, classes):
    """Hand-set promoter-enhancer contact model (see FINAL.md).

    score = logits[1] - logits[0]; all weight is put on the 'detected' logit.
    """
    idx = {f: i for i, f in enumerate(features)}
    det = classes.index("detected")
    F = len(features)

    # ---- linear part (log-odds contributions per scaled unit) ----
    lin = {
        # Genomic distance: dominant factor. 1 scaled unit ~ 0.4 log10 units;
        # contact frequency falls roughly as distance^-1 and CHiCAGO power falls with it.
        "log10_distance": -1.0,
        # Candidate-enhancer activity: H3K27ac strength is the best marker of an active enhancer.
        "other_end_h3k27ac_signal": 0.45,
        "other_end_h3k4me1_signal": 0.20,
        # Coverage fractions partly reflect short fragments (less read power): small weights.
        "other_end_h3k27ac_fraction": 0.10,
        "other_end_enhancer_fraction": 0.05,
        "other_end_h3k4me1_fraction": 0.0,
        # Promoter activity: active (acetylated) promoters make many more called contacts.
        "bait_h3k27ac_present": 0.60,
        "bait_h3k27ac_signal": 0.25,
        "bait_h3k4me1_present": 0.20,
        "bait_h3k4me1_signal": 0.10,
        "bait_h3k27ac_fraction": 0.10,
        "bait_h3k4me1_fraction": 0.05,
    }
    W0 = np.zeros((2, F))
    for f, w in lin.items():
        W0[det, idx[f]] = w
    b = np.zeros(2)
    b[det] = -3.2  # base rate ~4%

    # ---- hidden units ----
    units = []
    # 1) extra boost at short range (below ~150 kb), where called contacts concentrate
    units.append(({"log10_distance": -1.0}, -0.8, 0.6))
    # 2) flatten the penalty at the far end (pairs with zero reads were removed there)
    units.append(({"log10_distance": 1.0}, -0.6, 0.3))
    # 3) active promoter x strong enhancer synergy
    units.append(({"other_end_h3k27ac_signal": 0.7, "bait_h3k27ac_present": 1.0,
                   "bait_h3k27ac_signal": 0.3}, -1.0, 0.35))
    # 4) strong enhancer close by
    units.append(({"other_end_h3k27ac_signal": 0.6, "log10_distance": -0.6}, -0.6, 0.25))

    H = len(units)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ws, bias, out) in enumerate(units):
        for f, w in ws.items():
            W1[h, idx[f]] = w
        b1[h] = bias
        W2[det, h] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
