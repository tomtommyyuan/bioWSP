import numpy as np

# Hand-set evidence model for atrial fibrillation (AF) in 30 s ECG windows.
# Each piece of evidence is a saturating ramp built from two ReLUs:
#   ramp(f; lo, hi) = (relu(f - lo) - relu(f - hi)) / (hi - lo)   in [0, 1]
# The AF score is a weighted sum of ramps (all put into logits[1]; logits[0] = 0).

# (feature, lo, hi, weight): weight > 0 means a high value is evidence for AF.
RAMPS = [
    # Beat-to-beat irregularity (AF: "irregularly irregular" RR intervals).
    ("rmssd_norm",      0.05, 0.16,  1.5),
    ("rr_cv",           0.05, 0.14,  0.5),
    ("pnn50",           0.15, 0.55,  1.0),
    ("pnn20",           0.40, 0.80,  0.5),
    # Robust spread: isolated ectopic beats inflate RMSSD but barely move the MAD.
    ("rr_mad_ms",       15.0, 60.0,  2.0),
    # Many distinct RR values (dispersion over 50 ms bins).
    ("rr_entropy_bits", 1.50, 2.70,  1.0),
    # P waves: a consistent pre-beat waveform argues for organised atrial activity.
    ("p_corr_mean",     0.35, 0.75, -2.0),
    ("p_avg_ptp_mv",    0.04, 0.12, -0.5),
    # Rate: AF windows tend to be faster than sinus rhythm in these recordings.
    ("rr_median_ms",   600.0, 950.0, -0.5),
    # Turning points: AF RR series behave like random (TPR ~ 2/3). Very low TPR =
    # smooth (sinus-arrhythmia-like) changes; very high = bigeminy-like alternation.
    ("rr_tpr",          0.40, 0.55,  0.7),
    ("rr_tpr",          0.80, 0.92, -1.0),
    # Grossly implausible irregularity / beat counts are more likely noise or
    # detector failure than AF.
    ("rmssd_norm",      0.55, 0.90, -1.0),
    ("n_beats",         95.0, 130.0, -1.0),
    ("n_beats",         10.0, 20.0,  1.0),  # i.e. penalty for < 20 beats
]
BIAS = -4.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    H = 2 * len(RAMPS)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    af = classes.index("atrial_fibrillation")
    bias = BIAS
    for k, (name, lo, hi, w) in enumerate(RAMPS):
        j = idx[name]
        W1[2 * k, j] = 1.0
        b1[2 * k] = -lo
        W1[2 * k + 1, j] = 1.0
        b1[2 * k + 1] = -hi
        W2[af, 2 * k] = w / (hi - lo)
        W2[af, 2 * k + 1] = -w / (hi - lo)
    # The last ramp is a "too few beats" penalty: weight +1 on ramp(n; 10, 20)
    # plus a constant -1 equals -1 * (1 - ramp), i.e. -1 below 10 beats, 0 above 20.
    bias -= 1.0
    b = np.zeros(2)
    b[af] = bias
    W0 = np.zeros((2, F))
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
