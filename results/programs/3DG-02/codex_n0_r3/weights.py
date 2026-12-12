import numpy as np


def build(features, classes):
    """Hand-set occupancy evidence; no training, data access, or randomness."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {
        "not_a_boundary", "strong_boundary"
    }:
        raise ValueError("Unexpected classes")

    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    hidden_rows, hidden_biases, hidden_gains = [], [], []

    def feature(name, scale):
        row = np.zeros(n, dtype=np.float64)
        row[idx[name]] = scale
        return row

    def hinge(row, threshold, gain):
        hidden_rows.append(row.copy())
        hidden_biases.append(-float(threshold))
        hidden_gains.append(float(gain))

    def concave(row, gain, cap=False):
        # A hand-drawn log-like curve. It remains increasing, but each
        # additional unit contributes less. Signal and context are capped;
        # local peak counts retain a small positive slope in the far tail.
        knots = (1.0, 2.0, 4.0, 8.0, 16.0)
        slopes = (1.0, 0.60, 0.35, 0.18, 0.09, 0.0 if cap else 0.045)
        linear[:] += gain * slopes[0] * row
        for threshold, before, after in zip(knots, slopes, slopes[1:]):
            hinge(row, threshold, gain * (after - before))

    def minimum(left, right, gain):
        # min(a, b) = a - relu(a - b), exactly in a single hidden layer.
        linear[:] += gain * left
        hinge(left - right, 0.0, -gain)

    def enrichment(row, gain):
        # Only positive local enrichment contributes. Its reward saturates
        # so that an isolated weak site cannot win just by being isolated.
        for threshold, slope_change in (
            (0.0, 0.80), (1.0, -0.40), (3.0, -0.25), (6.0, -0.15)
        ):
            hinge(row, threshold, gain * slope_change)

    # A radius-25-kb window spans 50 kb: multiply per-kb densities by 50.
    # The two signal scales are chosen constants, reflecting the different
    # raw CTCF and RAD21 ranges in TASK.md, not measured mean peak strengths.
    ctcf = feature("ctcf_peak_density_25kb", 50.0)
    rad21 = feature("rad21_peak_density_25kb", 50.0)
    ctcf_signal = feature("ctcf_signal_sum_25kb", 1.0 / 150.0)
    rad21_signal = feature("rad21_signal_sum_25kb", 1.0 / 75.0)

    # Express the 200-kb window as occupancy per 50 kb. Densities already
    # account for window length; only signal sums need division by four.
    ctcf_context = feature("ctcf_peak_density_100kb", 50.0)
    rad21_context = feature("rad21_peak_density_100kb", 50.0)
    ctcf_signal_context = feature("ctcf_signal_sum_100kb", 1.0 / 600.0)
    rad21_signal_context = feature("rad21_signal_sum_100kb", 1.0 / 300.0)
    motif = feature("ctcf_motif_density_25kb", 50.0)
    motif_context = feature("ctcf_motif_density_100kb", 50.0)

    # Occupied sites dominate. Multiple sites provide redundant barriers;
    # assay amplitude is supportive but is less trustworthy at extremes.
    concave(ctcf, 1.30)
    concave(rad21, 0.85)
    concave(ctcf_signal, 0.65, cap=True)
    concave(rad21_signal, 0.45, cap=True)
    minimum(ctcf, rad21, 0.60)

    # A small amount of broad support helps identify occupied neighborhoods.
    concave(ctcf_context, 0.22, cap=True)
    concave(rad21_context, 0.16, cap=True)
    concave(ctcf_signal_context, 0.08, cap=True)
    concave(rad21_signal_context, 0.06, cap=True)

    enrichment(
        0.75 * (ctcf - ctcf_context)
        + 0.25 * (ctcf_signal - ctcf_signal_context),
        0.35,
    )
    enrichment(
        0.75 * (rad21 - rad21_context)
        + 0.25 * (rad21_signal - rad21_signal_context),
        0.25,
    )

    # Sequence motifs alone do not establish occupancy. Reward them weakly
    # only to the extent that the same window also contains CTCF peaks.
    minimum(motif, ctcf, 0.10)
    minimum(motif_context, ctcf_context, 0.025)

    h = len(hidden_rows)
    assert 1 <= h <= 64
    positive = classes.index("strong_boundary")
    w0 = np.zeros((2, n), dtype=np.float64)
    w0[positive] = linear
    b = np.zeros(2, dtype=np.float64)
    # A convenient offset near the supplied rare-class log odds. Scores
    # are for ranking, not calibrated probabilities; this cannot affect AP.
    b[positive] = -6.0
    w2 = np.zeros((2, h), dtype=np.float64)
    w2[positive] = np.asarray(hidden_gains, dtype=np.float64)
    return {
        "W0": w0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
