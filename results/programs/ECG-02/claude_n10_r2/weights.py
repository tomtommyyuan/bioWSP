import numpy as np

# Each term is a clipped ramp: weight * clip((x - lo) / (hi - lo), 0, 1), where `lo` is a value typical of
# non-AF rhythm and `hi` a value typical of AF (hi < lo for features that fall in AF). A ramp needs two ReLUs:
# relu(s*(x-lo)) - relu(s*(x-hi)) with s = 1/(hi-lo) handles both directions.
TERMS = [
    # feature,          lo,    hi,   weight   (rationale)
    ("rmssd_norm",      0.05,  0.22, 1.0),   # beat-to-beat irregularity, normalised for rate
    ("rr_cv",           0.05,  0.17, 1.0),   # global dispersion of RR
    ("rr_mad_ms",       15.0,  70.0, 2.0),   # robust dispersion: ignores a few ectopic beats
    ("pnn50",           0.10,  0.60, 0.75),
    ("pnn20",           0.35,  0.85, 0.5),
    ("rr_entropy_bits", 1.20,  2.70, 1.5),   # RR spread over many 50 ms bins
    ("rr_tpr",          0.45,  0.64, 0.75),  # AF RR series is close to random (TPR ~ 2/3)
    ("p_corr_mean",     0.70,  0.25, 1.75),  # no repeatable P wave before beats in AF
    ("p_avg_ptp_mv",    0.10,  0.035, 0.5),  # flat averaged pre-beat segment in AF
    ("rr_median_ms",    850.0, 620.0, 0.5),  # AF in this database usually conducts fast
]

# Extra one-sided penalties (feature, knee, slope per unit beyond knee, direction):
PENALTIES = [
    # bigeminy / trigeminy give alternating RR -> TPR near 1, rarer in AF
    ("rr_tpr",       0.80, -8.0, +1),
    # implausibly short median RR -> noise detections rather than rhythm
    ("rr_median_ms", 330.0, -0.01, -1),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    rows, b1, w2 = [], [], []
    total = 0.0
    for f, lo, hi, w in TERMS:
        s = 1.0 / (hi - lo)
        r = np.zeros(n); r[idx[f]] = s
        rows.append(r.copy()); b1.append(-s * lo); w2.append(w)
        rows.append(r.copy()); b1.append(-s * hi); w2.append(-w)
        total += w
    for f, knee, slope, d in PENALTIES:
        r = np.zeros(n); r[idx[f]] = d
        rows.append(r); b1.append(-d * knee); w2.append(slope)
    W1 = np.array(rows, dtype=float)
    b1 = np.array(b1, dtype=float)
    w2 = np.array(w2, dtype=float)
    H = W1.shape[0]
    af = classes.index("atrial_fibrillation")
    W2 = np.zeros((2, H)); W2[af] = w2
    b = np.zeros(2); b[af] = -0.5 * total
    W0 = np.zeros((2, n))
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
