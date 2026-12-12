import numpy as np

# Hand-set evidence model for atrial fibrillation (AF) in 30-s ECG windows.
# Each piece of evidence is a clipped ramp clip((v.x - lo) / (hi - lo), 0, 1), built from two ReLU
# hidden units: relu((z - lo)/d) - relu((z - hi)/d).  The AF score is a weighted sum of the ramps
# plus a bias (a naive-Bayes-like sum of log-odds contributions).

# (terms {feature: coefficient}, lo, hi, weight on AF score)
RAMPS = [
    # Robust irregularity: MAD of RR relative to the median RR (ectopic beats barely move the MAD).
    ({"rr_mad_ms": 1.0, "rr_median_ms": -0.04}, -5.0, 25.0, 2.5),
    # Beat-to-beat irregularity, normalised by the mean RR.
    ({"rmssd_norm": 1.0}, 0.07, 0.22, 1.0),
    # Nearly every successive difference is > 20 ms in AF.
    ({"pnn20": 1.0}, 0.50, 0.85, 1.0),
    ({"pnn50": 1.0}, 0.25, 0.65, 0.6),
    # RR intervals spread over many 50-ms bins.
    ({"rr_entropy_bits": 1.0}, 1.6, 2.8, 2.0),
    # Random RR sequence -> turning-point ratio near 2/3 ...
    ({"rr_tpr": 1.0}, 0.50, 0.64, 0.8),
    # ... while alternation (bigeminy) drives it towards 1.
    ({"rr_tpr": 1.0}, 0.78, 0.90, -1.0),
    # No consistent P wave before the beats (low correlation between beats' pre-beat windows).
    ({"p_corr_mean": -1.0}, -0.75, -0.30, 2.5),
    # Small beat-averaged P-wave region (f waves average out).
    ({"p_avg_ptp_mv": -1.0}, -0.10, -0.03, 0.4),
    # Noise / missed-beat guards: extremely variable RR, too few or too many beats.
    ({"rr_cv": 1.0}, 0.40, 0.60, -3.0),
    ({"rmssd_norm": 1.0}, 0.55, 0.80, -1.0),
    ({"n_beats": -1.0}, -30.0, -18.0, -1.0),
    ({"n_beats": 1.0}, 85.0, 110.0, -0.5),
]
BIAS = -4.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    af = classes.index("atrial_fibrillation")
    nf = len(features)
    H = 2 * len(RAMPS)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (terms, lo, hi, w) in enumerate(RAMPS):
        d = hi - lo
        v = np.zeros(nf)
        for f, c in terms.items():
            v[idx[f]] = c / d
        W1[2 * k] = v
        b1[2 * k] = -lo / d
        W1[2 * k + 1] = v
        b1[2 * k + 1] = -hi / d
        W2[af, 2 * k] = w
        W2[af, 2 * k + 1] = -w
    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    b[af] = BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
