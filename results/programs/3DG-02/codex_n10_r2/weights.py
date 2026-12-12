"""Hand-set CTCF/cohesin local-enrichment model, with 56 ReLU units.

No training, data access, randomness, or external dependencies beyond numpy.
The output is a ranking score; the logits are not calibrated probabilities.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    expected = {
        "ctcf_peak_density_25kb", "ctcf_signal_sum_25kb",
        "ctcf_peak_density_100kb", "ctcf_signal_sum_100kb",
        "rad21_peak_density_25kb", "rad21_signal_sum_25kb",
        "rad21_peak_density_100kb", "rad21_signal_sum_100kb",
        "ctcf_motif_density_25kb", "ctcf_motif_density_100kb",
    }
    if len(features) != 10 or set(features) != expected:
        raise ValueError("Unexpected feature schema")
    if len(classes) != 2 or set(classes) != {
        "not_a_boundary", "strong_boundary"
    }:
        raise ValueError("Unexpected class schema")

    def feature(name, scale):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = scale
        return row

    # Densities become peak counts per 50 kb. Wider-window sums are divided
    # by four to express the same amount of genomic territory. The twofold
    # CTCF/RAD21 signal scaling reflects the supplied raw-unit ranges.
    c = feature("ctcf_peak_density_25kb", 50.0)
    r = feature("rad21_peak_density_25kb", 50.0)
    cb = feature("ctcf_peak_density_100kb", 50.0)
    rb = feature("rad21_peak_density_100kb", 50.0)
    s = feature("ctcf_signal_sum_25kb", 1.0 / 100.0)
    t = feature("rad21_signal_sum_25kb", 1.0 / 50.0)
    sb = feature("ctcf_signal_sum_100kb", 1.0 / 400.0)
    tb = feature("rad21_signal_sum_100kb", 1.0 / 200.0)
    m = feature("ctcf_motif_density_25kb", 50.0)
    mb = feature("ctcf_motif_density_100kb", 50.0)

    linear = np.zeros(len(features), dtype=np.float64)
    hidden_rows, hidden_biases, hidden_weights = [], [], []

    def add(row, weight):
        nonlocal linear
        linear += weight * row

    def add_log(row, weight):
        # Fixed piecewise-linear approximation to log(1 + z), saturating
        # at z=64. Each internal knot changes the slope using one ReLU.
        knots = np.array([0., 1., 2., 4., 8., 16., 32., 64.])
        values = np.log1p(knots)
        slopes = np.diff(values) / np.diff(knots)
        add(row, weight * slopes[0])
        for j in range(1, len(knots)):
            following = slopes[j] if j < len(slopes) else 0.0
            hidden_rows.append(row.copy())
            hidden_biases.append(-float(knots[j]))
            hidden_weights.append(float(weight * (following - slopes[j - 1])))

    # Two local peaks, or comparable signal, mark the first log-scale knot.
    for row in (c, r):
        add_log(row / 2.0, 1.0)
    for row in (s, t):
        add_log(row / 2.0, 0.5)

    # Partial background subtraction rewards local concentration, while
    # retaining some credit for occupancy shared across the wider region.
    context_weight = -0.6
    for row in (cb, rb):
        add_log(row / 2.0, context_weight)
    for row in (sb, tb):
        add_log(row / 2.0, context_weight * 0.5)

    # Sequence motifs are weaker evidence than measured protein binding.
    add(m, 0.05)
    add(mb, -0.025)

    pos = classes.index("strong_boundary")
    result = {
        "W0": np.zeros((2, len(features)), dtype=np.float64),
        "b": np.zeros(2, dtype=np.float64),
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.zeros((2, len(hidden_rows)), dtype=np.float64),
    }
    result["W0"][pos] = linear
    result["b"][pos] = -6.0  # Nominal rare-event offset; ranking is invariant.
    result["W2"][pos] = hidden_weights
    return result
