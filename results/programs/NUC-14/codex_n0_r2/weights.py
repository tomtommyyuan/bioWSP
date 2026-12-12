import numpy as np


def build(features, classes):
    """Hand-set CTCF affinity and PC-3 accessibility model; never fitted."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"not_occupied", "occupied"}:
        raise ValueError("Expected the two CTCF occupancy classes")

    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    hidden, biases, outputs = [], [], []

    def feature(name):
        v = np.zeros(n, dtype=np.float64)
        v[idx[name]] = 1.0
        return v

    def hinge(v, threshold, coefficient):
        hidden.append(v.copy())
        biases.append(-float(threshold))
        outputs.append(float(coefficient))

    motif_signal = feature("dnase_motif")
    window_signal = feature("dnase_100bp")
    broad_signal = feature("dnase_1kb")
    distance = feature("dnase_peak_distance")

    # The 101-bp measurement includes cuts beside a protected CTCF core.
    # All thresholds below are in the already supplied log2(1 + signal) units.
    local = 0.85 * window_signal + 0.15 * motif_signal
    linear += 18.0 * local
    # Continuous increasing curve: slopes 18, 10, 5, 2.5, 1, then 0.25.
    # The low-signal range is informative; extreme read depth has less weight.
    for threshold, slope_change in (
        (0.05, -8.0),
        (0.20, -5.0),
        (0.50, -2.5),
        (1.00, -1.5),
        (2.00, -0.75),
    ):
        hinge(local, threshold, slope_change)

    # Broad openness supports occupancy, but the site itself matters more.
    linear += 1.50 * broad_signal
    hinge(broad_signal, 0.30, -1.10)
    hinge(broad_signal, 1.00, -0.30)
    linear += 1.00 * feature("dnase_peak")

    # Distance is already log10(1 + bp). Beyond about 32 kb, additional
    # distance provides little evidence about an individual motif's occupancy.
    linear -= 0.28 * distance
    hinge(distance, 4.50, 0.28)

    # A modest, bounded footprint bonus. Mean signals do not resolve an actual
    # footprint, so this must remain much weaker than accessibility itself.
    protection = window_signal - motif_signal
    hinge(protection, 0.03, 1.20)
    hinge(protection, 0.40, -1.20)
    hinge(-protection, 0.15, -0.35)
    hinge(-protection, 0.65, 0.35)

    # Approximate CTCF core CCACCAGGGGGCGCT, with known degenerate positions.
    # These are deliberately hand-rounded preferences, not the HOCOMOCO PWM
    # and not frequencies estimated from examples. Columns are A, C, G, T.
    preferences = np.array([
        [0.03, 0.88, 0.04, 0.05],
        [0.02, 0.94, 0.02, 0.02],
        [0.82, 0.04, 0.06, 0.08],
        [0.06, 0.56, 0.34, 0.04],
        [0.13, 0.46, 0.06, 0.35],
        [0.91, 0.02, 0.04, 0.03],
        [0.02, 0.01, 0.95, 0.02],
        [0.35, 0.02, 0.60, 0.03],
        [0.06, 0.03, 0.54, 0.37],
        [0.02, 0.01, 0.95, 0.02],
        [0.06, 0.02, 0.83, 0.09],
        [0.12, 0.78, 0.02, 0.08],
        [0.40, 0.03, 0.54, 0.03],
        [0.09, 0.51, 0.34, 0.06],
        [0.13, 0.35, 0.08, 0.44],
    ], dtype=np.float64)
    log_odds = np.log(preferences / 0.25)

    # The exact database PWM and its orientation are not available. Consider
    # all six placements of this 15-bp core within the 20-bp candidate, in
    # both orientations. A positive-part threshold suppresses weak matches.
    # No unanchored flanking motif or bulk GC-content bonus is used.
    for matrix in (log_odds, log_odds[::-1, ::-1]):
        for start in range(-10, -4):
            affinity = np.zeros(n, dtype=np.float64)
            for j, row in enumerate(matrix):
                for base, weight in zip("ACGT", row):
                    affinity[idx[f"pos_{start + j}_{base}"]] = weight

            # Let q = core log odds - 6, and a = nonnegative local signal.
            # 0.32 relu(q) - 0.10 relu(q - 8a)
            # = 0.22 relu(q) + 0.10 min(relu(q), 8a).
            # Thus affinity helps even at silent sites, with a small extra
            # contribution when chromatin is accessible. This is an exact
            # one-hidden-layer interaction, not a fitted approximation.
            hinge(affinity, 6.0, 0.32)
            hinge(affinity - 8.0 * local, 6.0, -0.10)

    # This offset only chooses a rough score > 0 operating point. It has no
    # effect on AUPRC or AUROC, and is not a calibrated probability intercept.
    intercept = -5.0
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.stack(hidden)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden)), dtype=np.float64)
    positive = classes.index("occupied")
    W0[positive] = linear
    b[positive] = intercept
    W2[positive] = outputs
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
