import numpy as np

# Each evidence term is a clipped ramp of a linear combination of features:
#   t = clip((a.x - lo) / (hi - lo), 0, 1) = (relu(a.x - lo) - relu(a.x - hi)) / (hi - lo)
# built from two hidden ReLU units. The AF score is a weighted sum of the ramps plus a bias.
# Clipping keeps any single feature (e.g. a noisy window with absurd RR values) from dominating.
#
# (name, {feature: coef}, lo, hi, weight)
TERMS = [
    # Beat-to-beat irregularity normalised to rate: AF ~0.15-0.4, sinus < 0.05.
    ("rmssd_norm", {"rmssd_norm": 1.0}, 0.05, 0.20, 2.0),
    # Robust spread of RR relative to rate: high in AF, low in sinus and in sinus with isolated
    # ectopics (which inflate rmssd/sd but leave the median absolute deviation small).
    ("mad_rel", {"rr_mad_ms": 1.0, "rr_median_ms": -0.03}, 0.0, 50.0, 2.0),
    # Most successive differences are large in AF.
    ("pnn50", {"pnn50": 1.0}, 0.25, 0.70, 1.0),
    # RR intervals spread over many 50 ms bins.
    ("entropy", {"rr_entropy_bits": 1.0}, 1.5, 3.0, 1.0),
    # Random (uncorrelated) RR sequence gives TPR ~2/3; smooth sinus-arrhythmia trends give low TPR.
    ("tpr_low", {"rr_tpr": 1.0}, 0.35, 0.52, 0.7),
    # Bigeminy / strict alternation gives TPR near 1: not AF.
    ("tpr_high", {"rr_tpr": 1.0}, 0.76, 0.90, -2.0),
    # Consistent P wave before each beat -> organised atrial activity -> not AF.
    ("p_corr", {"p_corr_mean": 1.0}, 0.25, 0.75, -2.0),
    # A clear averaged P wave (f-waves average out in AF).
    ("p_amp", {"p_avg_ptp_mv": 1.0}, 0.03, 0.10, -0.5),
    # AF in this database tends to have a faster ventricular rate (shorter median RR).
    ("rate", {"rr_median_ms": -1.0}, -900.0, -600.0, 0.5),
    # Extremely large variability usually means missed/extra beat detections (noise), not AF.
    ("cv_extreme", {"rr_cv": 1.0}, 0.45, 0.70, -1.0),
]
BIAS = -3.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    F = len(features)
    H = 2 * len(TERMS)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    af = cidx["atrial_fibrillation"]
    for k, (_, coefs, lo, hi, w) in enumerate(TERMS):
        for f, c in coefs.items():
            W1[2 * k, idx[f]] = c
            W1[2 * k + 1, idx[f]] = c
        b1[2 * k] = -lo
        b1[2 * k + 1] = -hi
        s = w / (hi - lo)
        W2[af, 2 * k] = s
        W2[af, 2 * k + 1] = -s
    W0 = np.zeros((2, F))
    b = np.zeros(2)
    b[af] = BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
