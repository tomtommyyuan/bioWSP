import numpy as np

# Rough 99th-percentile scales (from TASK.md) used to put raw units on a common footing.
SCALE = {
    "ctcf_peak_density_25kb": 0.10,
    "ctcf_signal_sum_25kb": 672.0,
    "ctcf_peak_density_100kb": 0.07,
    "ctcf_signal_sum_100kb": 2165.0,
    "rad21_peak_density_25kb": 0.10,
    "rad21_signal_sum_25kb": 340.0,
    "rad21_peak_density_100kb": 0.06,
    "rad21_signal_sum_100kb": 1031.0,
    "ctcf_motif_density_25kb": 0.08,
    "ctcf_motif_density_100kb": 0.05,
}

# Importance per p99 unit. Local (25 kb) CTCF+cohesin co-occupancy is the main
# signal of a strong boundary; the broad 100 kb context and motifs help less.
WEIGHT = {
    "ctcf_signal_sum_25kb": 1.0,
    "rad21_signal_sum_25kb": 1.2,
    "ctcf_peak_density_25kb": 0.5,
    "rad21_peak_density_25kb": 0.6,
    "ctcf_motif_density_25kb": 0.3,
    "ctcf_signal_sum_100kb": -1.6,
    "rad21_signal_sum_100kb": -1.6,
    "ctcf_peak_density_100kb": -0.8,
    "rad21_peak_density_100kb": -0.8,
    "ctcf_motif_density_100kb": 0.0,
}

# Concave (log-like) piecewise response on each feature, knots in p99 units:
# slope 1 until knot 1, then reduced. Limits the influence of extreme outliers.
KNOTS = [(1.0, 0.5), (2.0, 0.3)]  # (knot, slope reduction)
USE_HIDDEN = True
GATE_PENALTY = True
PAIR = {
    "ctcf_signal_sum_100kb": "ctcf_signal_sum_25kb",
    "rad21_signal_sum_100kb": "rad21_signal_sum_25kb",
    "ctcf_peak_density_100kb": "ctcf_peak_density_25kb",
    "rad21_peak_density_100kb": "rad21_peak_density_25kb",
    "ctcf_motif_density_100kb": "ctcf_motif_density_25kb",
}
AND_WEIGHT = 1.0  # CTCF-and-cohesin co-occupancy unit


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    c1 = classes.index("strong_boundary")
    c0 = classes.index("not_a_boundary")

    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    for f, w in WEIGHT.items():
        W0[c1, idx[f]] += 0.5 * w / SCALE[f]
        W0[c0, idx[f]] -= 0.5 * w / SCALE[f]

    out = {"W0": W0, "b": b}
    if not USE_HIDDEN:
        return out

    W1, b1, W2 = [], [], []
    for f, w in WEIGHT.items():
        if w < 0 and GATE_PENALTY:
            # penalty -|w|*wide becomes -|w|*min(wide, local): add back |w|*relu(wide - local)
            g = PAIR[f]
            row = np.zeros(nf)
            row[idx[f]] = 1.0 / SCALE[f]
            row[idx[g]] = -1.0 / SCALE[g]
            W1.append(row)
            b1.append(0.0)
            W2.append(-w)
            continue
        for k, red in KNOTS:
            row = np.zeros(nf)
            row[idx[f]] = 1.0 / SCALE[f]
            W1.append(row)
            b1.append(-k)
            W2.append(-red * w)
    if AND_WEIGHT:
        # fires when both local CTCF and local RAD21 signal are substantial
        row = np.zeros(nf)
        row[idx["ctcf_signal_sum_25kb"]] = 1.0 / SCALE["ctcf_signal_sum_25kb"]
        row[idx["rad21_signal_sum_25kb"]] = 1.0 / SCALE["rad21_signal_sum_25kb"]
        W1.append(row)
        b1.append(-0.6)
        W2.append(AND_WEIGHT)
    W1 = np.array(W1)
    b1 = np.array(b1, dtype=float)
    h = np.array(W2)
    W2m = np.zeros((2, len(h)))
    W2m[c1] = 0.5 * h
    W2m[c0] = -0.5 * h
    out.update({"W1": W1, "b1": b1, "W2": W2m})
    return out
