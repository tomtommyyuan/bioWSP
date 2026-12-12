import numpy as np

# Per-location "murmur evidence" weights on standardized summaries (hand-set priors).
# A murmur = turbulent flow -> sustained mid/high-frequency energy between S1 and S2,
# so: more power in 120-400 Hz, less in the 20-60 Hz band where S1/S2 dominate,
# flatter (less peaked) envelope, higher spectral entropy, more zero crossings.
SUMMARY_W = {
    "recorded_mask": 0.0,
    "envelope_autocorrelation_0p25_1p5_s": 0.5,
    "envelope_coefficient_of_variation": -1.0,
    "power_fraction_20_60_hz": -0.6,
    "power_fraction_60_120_hz": 0.0,
    "power_fraction_120_200_hz": 1.0,
    "power_fraction_200_400_hz": 0.8,
    "power_fraction_400_800_hz": -0.3,
    "spectral_entropy_20_800_hz": 0.2,
    "zero_crossings_per_second": 0.0,
}

# Relative weight of each auscultation site (paediatric murmurs: VSD/Still's at the
# lower left sternal border (TV) and apex (MV), flow/PS murmurs at PV, AS at AV).
LOC_W = {"AV": 1.0, "PV": 1.0, "TV": 1.0, "MV": 1.0}

MODE = "relu"  # "linear" or "relu"
RELU_THRESH = 1.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    D = len(features)
    locs = list(LOC_W)

    loc_vecs = []
    for loc in locs:
        v = np.zeros(D)
        for s, w in SUMMARY_W.items():
            v[idx[f"{loc}__{s}"]] = w
        loc_vecs.append(v * LOC_W[loc])

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    out = {}
    if MODE == "linear":
        W0[ci["murmur_present"]] = np.sum(loc_vecs, axis=0)
    else:
        # keep a linear part plus a relu per location that rewards a single strong site
        W0[ci["murmur_present"]] = 0.5 * np.sum(loc_vecs, axis=0)
        H = len(locs)
        W1 = np.stack(loc_vecs)
        b1 = -RELU_THRESH * np.ones(H)
        W2 = np.zeros((2, H))
        W2[ci["murmur_present"]] = 1.0
        out.update(W1=W1, b1=b1, W2=W2)
    out.update(W0=W0, b=b)
    return out
