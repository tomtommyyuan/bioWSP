import numpy as np

# Per-location "murmur evidence" direction, on standardized summaries.
# A murmur is turbulent flow: it adds sustained energy at ~100-400 Hz between S1 and S2,
# which shifts the power fraction away from the low band dominated by S1/S2 (20-60 Hz),
# flattens the spectrum (higher entropy), raises zero crossings, and fills in the gaps of
# the envelope (lower coefficient of variation, a less peaky, less sharply periodic envelope).
SUMMARY_W = {
    "recorded_mask": 0.0,
    "envelope_autocorrelation_0p25_1p5_s": -0.2,
    "envelope_coefficient_of_variation": -0.6,
    "power_fraction_20_60_hz": -0.7,
    "power_fraction_60_120_hz": -0.1,
    "power_fraction_120_200_hz": 0.7,
    "power_fraction_200_400_hz": 1.0,
    "power_fraction_400_800_hz": -0.2,
    "spectral_entropy_20_800_hz": 0.4,
    "zero_crossings_per_second": 0.0,
}

# Common paediatric murmurs (innocent Still's / flow murmurs, VSD, pulmonary stenosis) are
# best heard at the left sternal border and pulmonary area; aortic slightly less often.
LOC_W = {"AV": 0.9, "PV": 1.1, "TV": 1.1, "MV": 1.0}
LOCS = ["AV", "PV", "TV", "MV"]

# Max-like pooling: a murmur is often loud at one location only, so add a hinge on each
# location's evidence that rewards a strongly abnormal single site.
HINGE_T = 1.0
HINGE_W = 0.5
LIN_SCALE = 0.25  # linear term is the (weighted) average over the four locations


def _loc_vector(features, loc):
    v = np.zeros(len(features))
    for i, f in enumerate(features):
        l, s = f.split("__", 1)
        if l == loc:
            v[i] = SUMMARY_W.get(s, 0.0)
    return v


def build(features, classes):
    c1 = classes.index("murmur_present")
    c0 = 1 - c1
    D = len(features)
    W0 = np.zeros((2, D))
    b = np.zeros(2)
    W1 = np.zeros((len(LOCS), D))
    b1 = np.zeros(len(LOCS))
    W2 = np.zeros((2, len(LOCS)))
    for h, loc in enumerate(LOCS):
        v = _loc_vector(features, loc)
        W0[c1] += LIN_SCALE * LOC_W[loc] * v
        W1[h] = v
        b1[h] = -HINGE_T
        W2[c1, h] = HINGE_W * LOC_W[loc]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
