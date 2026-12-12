import numpy as np

# Prior direction of each summary for "murmur present" (per location, standardized units).
# A murmur is turbulent flow: sustained energy between S1 and S2, mostly 100-400 Hz,
# so the spectrum shifts up, the envelope becomes flatter (lower CV) and the
# low-frequency S1/S2 share (20-60 Hz) drops.
SUMMARY_W = {
    "recorded_mask": 0.10,
    "envelope_autocorrelation_0p25_1p5_s": 0.30,
    "envelope_coefficient_of_variation": -1.30,
    "power_fraction_20_60_hz": -0.50,
    "power_fraction_60_120_hz": 0.30,
    "power_fraction_120_200_hz": 0.80,
    "power_fraction_200_400_hz": 0.80,
    "power_fraction_400_800_hz": 0.00,
    "spectral_entropy_20_800_hz": 0.30,
    "zero_crossings_per_second": 0.00,
}

LOC_W = {"AV": 1.0, "PV": 1.0, "TV": 1.0, "MV": 1.0}

# Hidden layer: per-location murmur score passed through relu above a threshold,
# so a murmur loud at a single site (max-like pooling) still counts.
HIDDEN = True
HID_THRESH = 1.0
HID_GAIN = 1.0
LIN_GAIN = 1.0


def _loc_vector(features, loc):
    v = np.zeros(len(features))
    for i, f in enumerate(features):
        l, s = f.split("__", 1)
        if l == loc:
            v[i] = SUMMARY_W.get(s, 0.0)
    return v


def build(features, classes):
    n = len(features)
    locs = ["AV", "PV", "TV", "MV"]
    lin = np.zeros(n)
    rows = []
    for loc in locs:
        v = _loc_vector(features, loc)
        lin += LOC_W[loc] * v
        rows.append(v)
    pos = classes.index("murmur_present")
    neg = classes.index("murmur_absent")
    W0 = np.zeros((2, n))
    W0[pos] = 0.5 * LIN_GAIN * lin
    W0[neg] = -0.5 * LIN_GAIN * lin
    out = {"W0": W0, "b": np.zeros(2)}
    if HIDDEN:
        W1 = np.array(rows)
        # normalize each row to unit norm so threshold is in sd units
        W1 = W1 / np.linalg.norm(W1, axis=1, keepdims=True)
        b1 = -HID_THRESH * np.ones(len(locs))
        W2 = np.zeros((2, len(locs)))
        W2[pos] = 0.5 * HID_GAIN * np.array([LOC_W[l] for l in locs]) * np.linalg.norm(np.array(rows), axis=1)
        W2[neg] = -W2[pos]
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
