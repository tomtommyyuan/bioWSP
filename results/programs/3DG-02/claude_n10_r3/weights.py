import numpy as np

# Rough 99th-percentile scale of each raw input (from TASK.md), used to put the
# inputs on a common "fraction of a high value" footing.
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

# Weight per unit of scaled input (prior belief of importance).
LINEAR = {
    "ctcf_peak_density_25kb": 1.0,
    "ctcf_signal_sum_25kb": 1.0,
    "ctcf_peak_density_100kb": -2.5,
    "ctcf_signal_sum_100kb": -2.5,
    "rad21_peak_density_25kb": 1.0,
    "rad21_signal_sum_25kb": 1.5,
    "rad21_peak_density_100kb": -2.5,
    "rad21_signal_sum_100kb": -2.5,
    "ctcf_motif_density_25kb": 0.2,
    "ctcf_motif_density_100kb": 0.1,
}


# Co-occupancy: strong boundaries sit on strong CTCF sites that also hold cohesin.
HIDDEN = [
    ({"ctcf_signal_sum_25kb": 1.0, "rad21_signal_sum_25kb": 1.0}, -1.0, 2.0),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("strong_boundary")
    neg = 1 - pos
    d = len(features)

    w = np.zeros(d)
    for f, v in LINEAR.items():
        w[idx[f]] = v / SCALE[f]

    W0 = np.zeros((2, d))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b = np.zeros(2)

    # Hidden units (one layer of ReLUs), each (input-weight dict, bias, output weight).
    hidden = []
    for spec, bias, out in HIDDEN:
        v = np.zeros(d)
        for f, c in spec.items():
            v[idx[f]] = c / SCALE[f]
        hidden.append((v, bias, out))
    if not hidden:
        return {"W0": W0, "b": b}
    W1 = np.array([h[0] for h in hidden])
    b1 = np.array([h[1] for h in hidden], dtype=float)
    W2 = np.zeros((2, len(hidden)))
    W2[pos] = [h[2] / 2 for h in hidden]
    W2[neg] = [-h[2] / 2 for h in hidden]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
