import numpy as np

LOCATIONS = ["AV", "PV", "TV", "MV"]

# Per-location "murmur evidence" weights on standardized summaries (hand-set, prior knowledge):
# - a murmur is turbulent flow: sustained energy in the ~100-400 Hz range between S1 and S2
#   -> more power in 120-200 / 200-400 Hz, less (relative) power in the 20-60 Hz band where
#      normal S1/S2 energy concentrates, a flatter spectrum (higher entropy);
# - the sound fills the silent intervals -> the envelope is less peaked (lower coefficient of
#   variation) and the beat-to-beat envelope pattern is somewhat less crisp;
# - 400-800 Hz and zero crossings are only weakly positive: murmur energy reaches there,
#   but so does broadband noise (crying, talking, friction).
LOC_W = {
    "power_fraction_20_60_hz": -0.45,
    "power_fraction_60_120_hz": 0.05,
    "power_fraction_120_200_hz": 0.55,
    "power_fraction_200_400_hz": 0.65,
    "power_fraction_400_800_hz": 0.10,
    "spectral_entropy_20_800_hz": 0.30,
    "envelope_coefficient_of_variation": -0.50,
    "envelope_autocorrelation_0p25_1p5_s": -0.10,
    "zero_crossings_per_second": 0.05,
}

# Location priors: in paediatric screening murmurs (VSD, innocent Still's, PS, ASD flow) are
# commonly loudest at the left sternal border / pulmonic area and apex; keep near-equal.
LOC_SCALE = {"AV": 0.95, "PV": 1.05, "TV": 1.05, "MV": 1.0}

THRESH = [0.8, 1.8]          # hinge thresholds for max-like aggregation
HINGE_GAIN = [0.6, 0.6]
LINEAR_GAIN = 0.30           # per location, i.e. a mean over the four sites


def _loc_vector(features, loc):
    idx = {f: i for i, f in enumerate(features)}
    v = np.zeros(len(features))
    for name, w in LOC_W.items():
        key = f"{loc}__{name}"
        if key in idx:
            v[idx[key]] = w * LOC_SCALE[loc]
    return v


def build(features, classes):
    D = len(features)
    pos = classes.index("murmur_present")
    neg = 1 - pos

    loc_vecs = [_loc_vector(features, loc) for loc in LOCATIONS]

    # Linear part: average evidence over locations (murmurs radiate to several sites).
    W0 = np.zeros((2, D))
    for v in loc_vecs:
        W0[pos] += LINEAR_GAIN * v
    b = np.zeros(2)

    # Hidden part: per-location hinges so one strongly abnormal site counts even if others are quiet.
    rows, b1, gains = [], [], []
    for v in loc_vecs:
        for t, g in zip(THRESH, HINGE_GAIN):
            rows.append(v.copy())
            b1.append(-t)
            gains.append(g)
    W1 = np.array(rows)
    b1 = np.array(b1)
    W2 = np.zeros((2, len(rows)))
    W2[pos] = np.array(gains)

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
