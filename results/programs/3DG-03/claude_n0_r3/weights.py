import numpy as np

# Hand-set weights (no fitting). Score = logit[detected] - logit[not_detected].
# All weight goes into the 'detected' row; the 'not_detected' row is zero.

LINEAR = {
    # Genomic distance dominates contact detection: read counts (and hence CHiCAGO power)
    # fall roughly as a power law of distance. One scaled unit is ~0.4 log10 units,
    # i.e. a ~2.5x change in distance -> roughly 2.5-3x change in detection odds.
    "log10_distance": -1.1,
    # Candidate-enhancer activity: H3K27ac strength is the best single mark of an active
    # enhancer engaged with promoters; H3K4me1 adds a little. Coverage fractions are weak
    # because they are confounded with (small) fragment length, which lowers read power.
    "other_end_enhancer_fraction": 0.05,
    "other_end_h3k4me1_fraction": 0.0,
    "other_end_h3k27ac_fraction": 0.10,
    "other_end_h3k4me1_signal": 0.15,
    "other_end_h3k27ac_signal": 0.35,
    # Promoter activity: active (acetylated) promoters are hubs with many more detected
    # contacts, and their baits typically yield more captured reads.
    "bait_h3k4me1_fraction": 0.05,
    "bait_h3k27ac_fraction": 0.10,
    "bait_h3k4me1_signal": 0.10,
    "bait_h3k27ac_signal": 0.20,
    "bait_h3k4me1_present": 0.20,
    "bait_h3k27ac_present": 0.50,
}

# Base rate ~4% -> logit about -3.2; shift for the mean contribution of the 0/1 flags.
BIAS = -3.5

# One small hidden unit: synergy between an active promoter and a strongly acetylated
# enhancer (both ends active -> extra boost).
HIDDEN = [
    ({"other_end_h3k27ac_signal": 1.0, "bait_h3k27ac_present": 1.0}, -1.0, 0.25),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["detected"]
    n = len(features)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b[pos] = BIAS

    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ws, bias, out) in enumerate(HIDDEN):
        for f, w in ws.items():
            W1[h, idx[f]] = w
        b1[h] = bias
        W2[pos, h] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
