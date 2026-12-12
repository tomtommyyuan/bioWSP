import numpy as np

LOCATIONS = ["AV", "PV", "TV", "MV"]

# Per-location "murmur evidence" direction (inputs are z-scores).
# A murmur is turbulent flow: sustained energy at ~100-400 Hz between S1 and S2,
# so the spectrum shifts up out of the 20-120 Hz heart-sound band, spectral
# entropy rises and the envelope becomes less peaked (lower CV).
# Broadband recording noise also shifts power up (mostly >400 Hz) and destroys the
# beat-to-beat regularity, so 400-800 Hz gets only a small weight and the
# envelope autocorrelation a small positive weight (a murmur repeats every beat).
SIGNAL_WEIGHTS = {
    "power_fraction_20_60_hz": -0.50,
    "power_fraction_60_120_hz": -0.20,
    "power_fraction_120_200_hz": +0.80,
    "power_fraction_200_400_hz": +1.00,
    "power_fraction_400_800_hz": +0.10,
    "spectral_entropy_20_800_hz": +0.30,
    "envelope_coefficient_of_variation": -0.60,
    "envelope_autocorrelation_0p25_1p5_s": +0.20,
    "zero_crossings_per_second": +0.15,
}

# Standardized training medians (TASK.md table); an absent location is filled with
# exactly these values, so its location score equals the median score.
MEDIANS = {
    "AV": [-0.20, -0.24, -0.14, -0.18, -0.24, -0.22, -0.11, +0.21, -0.04],
    "PV": [-0.22, -0.18, -0.19, -0.20, -0.16, -0.27, -0.07, +0.18, -0.09],
    "TV": [-0.21, -0.19, -0.19, -0.16, -0.15, -0.31, -0.04, +0.13, -0.11],
    "MV": [-0.22, -0.19, -0.14, -0.19, -0.27, -0.17, -0.09, +0.29, -0.01],
}
MEDIAN_ORDER = [
    "envelope_autocorrelation_0p25_1p5_s",
    "envelope_coefficient_of_variation",
    "power_fraction_120_200_hz",
    "power_fraction_200_400_hz",
    "power_fraction_20_60_hz",
    "power_fraction_400_800_hz",
    "power_fraction_60_120_hz",
    "spectral_entropy_20_800_hz",
    "zero_crossings_per_second",
]

# Thresholds (in units of the location score's rough std above its median) for
# hinge units: a murmur is often loud at one or two locations only, so the
# strongest location should count more than the average.
THRESHOLDS = [0.5, 1.5]
HINGE_GAIN = [0.6, 0.6]
LINEAR_GAIN = 0.25  # per-location linear share (mean-like evidence)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    c_pos = classes.index("murmur_present")
    c_neg = classes.index("murmur_absent")

    # Rough std of a location score if features were independent unit-variance;
    # features are correlated (power fractions sum to 1), so this is only a scale.
    norm = float(np.sqrt(sum(w * w for w in SIGNAL_WEIGHTS.values())))

    loc_vecs, loc_med = [], []
    for loc in LOCATIONS:
        v = np.zeros(D)
        for name, w in SIGNAL_WEIGHTS.items():
            v[idx[f"{loc}__{name}"]] = w / norm
        med = sum(
            SIGNAL_WEIGHTS[n] / norm * m for n, m in zip(MEDIAN_ORDER, MEDIANS[loc])
        )
        loc_vecs.append(v)
        loc_med.append(med)

    W1, b1 = [], []
    hinge_out = []
    for v, med in zip(loc_vecs, loc_med):
        for t, g in zip(THRESHOLDS, HINGE_GAIN):
            W1.append(v)
            b1.append(-(med + t))
            hinge_out.append(g)
    W1 = np.array(W1)
    b1 = np.array(b1)
    H = W1.shape[0]

    W2 = np.zeros((2, H))
    W2[c_pos] = np.array(hinge_out)

    W0 = np.zeros((2, D))
    for v in loc_vecs:
        W0[c_pos] += LINEAR_GAIN * v
    b = np.zeros(2)

    return {
        "W0": W0.astype(np.float64),
        "b": b,
        "W1": W1.astype(np.float64),
        "b1": b1.astype(np.float64),
        "W2": W2.astype(np.float64),
    }
