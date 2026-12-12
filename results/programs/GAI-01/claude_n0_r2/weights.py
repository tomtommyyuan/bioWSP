import numpy as np

# Hand-set evidence weights (positive = more parkinsonian), on standardized inputs.
PD_WEIGHTS = {
    # Stride-time variability is the most robust gait marker of PD (Hausdorff et al.).
    "left_stride_cv": 0.9,
    "right_stride_cv": 0.9,
    # Longer stance / double support: cautious, shuffling gait.
    "left_stance_fraction": 0.5,
    "right_stance_fraction": 0.5,
    # Slightly longer, slower strides in PD (weak).
    "left_stride_mean_s": 0.2,
    "right_stride_mean_s": 0.2,
    # Reduced heel-strike / push-off peaks: flatter force profile.
    "left_normalized_force_p95": -0.4,
    "right_normalized_force_p95": -0.4,
    "left_normalized_force_iqr": -0.2,
    "right_normalized_force_iqr": -0.2,
    # PD is often asymmetric in onset.
    "stride_time_asymmetry": 0.3,
    "stance_fraction_asymmetry": 0.3,
}

# Features whose contribution is capped (above CAP SDs) so single outliers cannot dominate the ranking.
CAPPED = [
    "left_stride_cv", "right_stride_cv",
    "left_stance_fraction", "right_stance_fraction",
    "left_stride_mean_s", "right_stride_mean_s",
    "stride_time_asymmetry", "stance_fraction_asymmetry",
]
CAP = 2.5
BIAS = 0.6  # centres the score near the training median subject


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pd_i, co_i = cidx["parkinsons"], cidx["control"]
    n = len(features)

    d = np.zeros(n)
    for f, w in PD_WEIGHTS.items():
        d[idx[f]] = w

    W0 = np.zeros((2, n))
    W0[pd_i] = d / 2
    W0[co_i] = -d / 2
    b = np.array([0.0, 0.0])
    b[pd_i] = BIAS / 2
    b[co_i] = -BIAS / 2

    # Hidden units: relu(x_f - CAP); subtracting w * that caps feature f's contribution at w * CAP.
    H = len(CAPPED)
    W1 = np.zeros((H, n))
    b1 = np.full(H, -CAP)
    W2 = np.zeros((2, H))
    for h, f in enumerate(CAPPED):
        W1[h, idx[f]] = 1.0
        w = PD_WEIGHTS[f]
        W2[pd_i, h] = -w / 2
        W2[co_i, h] = w / 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
