import numpy as np

# Each term is a saturating ramp of one feature: 0 below `lo`, `weight` above `hi`, linear in between
# (or the reverse when lo > hi, i.e. a ramp that rises as the feature falls). A ramp is built from two
# ReLU hidden units: (relu(s*(x-lo)) - relu(s*(x-hi))) * weight / |hi-lo|, with s = sign(hi-lo).
# The score is the sum of all ramps plus a bias. All ranges are clinical / physiological priors.
TERMS = [
    # feature,          lo,    hi,    weight   rationale
    # --- irregularity of the ventricular response ("irregularly irregular") ---
    ("rr_entropy_bits", 1.6,   2.8,   2.0),   # AF spreads RR over many 50 ms bins; sinus/ectopy uses few
    ("rr_mad_ms",       15.0,  50.0,  2.0),   # robust spread: isolated ectopic beats barely move the MAD
    ("rmssd_norm",      0.08,  0.20,  1.5),   # beat-to-beat variability relative to the mean RR
    ("rr_cv",           0.06,  0.14,  1.0),   # overall dispersion
    ("pnn50",           0.15,  0.55,  1.0),   # most successive differences are large in AF
    ("pnn20",           0.40,  0.85,  0.7),
    # --- no organised sequence: random RR series have a turning-point ratio near 2/3 ---
    ("rr_tpr",          0.50,  0.64,  0.4),
    ("rr_tpr",          0.78,  0.92, -1.5),  # alternating patterns (bigeminy) give TPR near 1
    # --- absence of a consistent P wave before each beat ---
    ("p_corr_mean",     0.25,  0.65, -2.0),   # repeatable P wave -> high correlation across beats
    ("p_avg_ptp_mv",    0.03,  0.10, -0.8),   # averaged P wave survives averaging only if present
    # --- rate: AF in these patients usually runs faster than their sinus rhythm ---
    ("rr_median_ms",    900.0, 650.0, 0.4),
    # --- implausibly few beats: signal loss / noise, features unreliable or imputed ---
    ("n_beats",         20.0,  10.0, -2.5),
]
BIAS = -4.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    H = 2 * len(TERMS)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (name, lo, hi, w) in enumerate(TERMS):
        j = idx[name]
        s = 1.0 if hi > lo else -1.0
        scale = w / abs(hi - lo)
        # unit a: relu(s*(x - lo)); unit b: relu(s*(x - hi))
        W1[2 * k, j] = s
        b1[2 * k] = -s * lo
        W1[2 * k + 1, j] = s
        b1[2 * k + 1] = -s * hi
        # put the contribution half on each class logit so score = logits[1] - logits[0]
        W2[1, 2 * k] += 0.5 * scale
        W2[0, 2 * k] -= 0.5 * scale
        W2[1, 2 * k + 1] -= 0.5 * scale
        W2[0, 2 * k + 1] += 0.5 * scale
    ci = {c: i for i, c in enumerate(classes)}
    b = np.zeros(2)
    b[ci["atrial_fibrillation"]] = 0.5 * BIAS
    b[ci["other_rhythm"]] = -0.5 * BIAS
    if ci["atrial_fibrillation"] == 0:  # keep the score sign right if class order were swapped
        W2 = W2[::-1].copy()
    return {
        "W0": np.zeros((2, nf)),
        "b": b,
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
