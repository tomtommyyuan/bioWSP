import numpy as np

# Hand-set weights. No data was used: every constant below comes from what a
# murmur does to a phonocardiogram (turbulent flow -> sustained mid/high
# frequency energy between S1 and S2, flatter spectrum, less peaked envelope).

# Per-summary evidence weights for "murmur present" (on standardized inputs).
SUMMARY_W = {
    "recorded_mask": 0.0,                         # recording or not is not evidence
    "envelope_autocorrelation_0p25_1p5_s": -0.10,  # murmur fills the cycle -> slightly less crisp periodicity
    "envelope_coefficient_of_variation": -0.60,    # murmur makes envelope less peaked
    "power_fraction_20_60_hz": -0.50,             # S1/S2 + rumble baseline; relatively less when murmur present
    "power_fraction_60_120_hz": -0.15,
    "power_fraction_120_200_hz": 0.60,            # core murmur band (pediatric systolic murmurs ~100-400 Hz)
    "power_fraction_200_400_hz": 0.90,            # harsh/turbulent component
    "power_fraction_400_800_hz": 0.25,            # partly murmur, partly noise/friction -> modest
    "spectral_entropy_20_800_hz": 0.35,           # flatter, broadband spectrum
    "zero_crossings_per_second": 0.20,            # higher dominant frequency
}

# Location emphasis: paediatric murmurs (VSD, Still's, PS, ASD flow) are heard
# best along the left sternal border / apex / pulmonary area.
LOC_W = {"AV": 0.9, "PV": 1.0, "TV": 1.1, "MV": 1.0}

# A murmur may be loud at only one site: add a hinge per location so that one
# strongly abnormal site counts more than a mild shift spread over all sites.
HINGE_T = 1.0
HINGE_W = 0.6


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    locs = list(LOC_W.keys())

    # per-location score vectors (unit-scale for a location)
    loc_vecs = []
    for loc in locs:
        v = np.zeros(D)
        for s, w in SUMMARY_W.items():
            name = f"{loc}__{s}"
            if name in idx:
                v[idx[name]] = w
        loc_vecs.append(v)

    # Linear part: weighted sum of per-location evidence
    lin = np.zeros(D)
    for loc, v in zip(locs, loc_vecs):
        lin += LOC_W[loc] * v
    lin /= len(locs)

    pos = classes.index("murmur_present")
    neg = 1 - pos

    W0 = np.zeros((2, D))
    W0[pos] = lin
    b = np.zeros(2)

    # Hidden layer: one hinge per location on that location's evidence.
    # Normalize each location vector so its score is ~ unit-variance-ish scale.
    H = len(locs)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (loc, v) in enumerate(zip(locs, loc_vecs)):
        n = np.linalg.norm(v)
        W1[h] = v / n
        b1[h] = -HINGE_T
        W2[pos, h] = HINGE_W * LOC_W[loc]
    _ = neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
