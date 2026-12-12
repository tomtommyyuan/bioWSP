import numpy as np

# Hand-set class profiles (no data used). Order of classes: epithelial, lymphocyte, neutrophil, macrophage.
# Each entry: feature -> (class means, pooled within-class sd, discount factor for correlation with other features)
# The model is a tempered naive-Gaussian (LDA-like) discriminant: for each feature
#   logit_k += c * (mu_k * x - mu_k^2 / 2) / sd^2
# which is linear in x. ln(area) is approximated by a piecewise-linear function built from ReLU hinges.
PROFILES = {
    # size: lymphocytes small, epithelial and macrophage large, neutrophil in between
    "ln_area":        ([3.70, 2.95, 3.35, 3.85], 0.38, 1.0),
    # shape
    "eccentricity":   ([0.66, 0.55, 0.70, 0.70], 0.15, 0.5),
    "solidity":       ([0.955, 0.965, 0.925, 0.935], 0.022, 0.8),
    "circularity":    ([0.90, 0.935, 0.84, 0.86], 0.06, 0.4),
    # staining: lymphocytes dense dark, epithelial / macrophage paler vesicular
    "h_od_mean":      ([0.45, 0.70, 0.60, 0.40], 0.18, 0.8),
    "h_od_sd":        ([0.18, 0.19, 0.22, 0.16], 0.07, 0.3),
    "e_od_mean":      ([0.10, 0.11, 0.14, 0.14], 0.06, 0.5),
    # chromatin texture: coarse clumps / nucleoli in epithelial, fine pale chromatin in macrophages
    "h_od_gradient":  ([0.45, 0.45, 0.45, 0.32], 0.15, 0.4),
    # lobulation of neutrophil nuclei: several dark blobs, strong contrast, smaller dark share
    "dark_blobs_cap": ([1.15, 1.05, 1.90, 1.30], 0.5, 0.8),
    "dark_fraction":  ([0.49, 0.50, 0.40, 0.47], 0.12, 0.4),
    "dark_contrast":  ([0.30, 0.30, 0.42, 0.28], 0.13, 0.4),
    # surroundings: pink cytoplasm around neutrophils / macrophages; crowded lymphocytes
    "ring_e_od_mean": ([0.10, 0.085, 0.13, 0.14], 0.06, 0.5),
    "ring_h_od_mean": ([0.20, 0.24, 0.16, 0.13], 0.12, 0.3),
}

PRIOR = np.array([10549, 10901, 523, 405], dtype=float)
# Macro F1 rewards predicting rare classes when their posterior is well below 0.5
RARE_BOOST = np.array([0.0, 0.0, np.log(3.0), np.log(4.0)])


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = list(classes)
    order = ["epithelial", "lymphocyte", "neutrophil", "macrophage"]
    perm = [order.index(c) for c in cls]  # map output row -> profile column
    F = len(features)
    K = len(cls)

    W0 = np.zeros((K, F))
    b = np.zeros(K)

    # ---- hidden units ----
    # area hinges for ln(area): chords through knots 8,16,32,64,128
    knots = [8.0, 16.0, 32.0, 64.0, 128.0]
    slopes = [np.log(2) / k for k in knots[:-1]] + [np.log(2) / 128.0]
    hidden_rows, hidden_bias = [], []
    # ln_area = ln8 + s0*(a-8) + sum_j (s_j - s_{j-1}) relu(a - k_j)
    la_lin = slopes[0]
    la_const = np.log(8.0) - slopes[0] * 8.0
    la_hinge = []
    for j in range(1, len(knots)):
        r = np.zeros(F)
        r[idx["area_um2"]] = 1.0
        hidden_rows.append(r)
        hidden_bias.append(-knots[j])
        la_hinge.append(slopes[j] - slopes[j - 1])
    # cap dark_blobs at 3: blobs_cap = blobs - relu(blobs - 3)
    r = np.zeros(F)
    r[idx["dark_blobs"]] = 1.0
    hidden_rows.append(r)
    hidden_bias.append(-3.0)
    H = len(hidden_rows)
    W1 = np.array(hidden_rows)
    b1 = np.array(hidden_bias)
    W2 = np.zeros((K, H))

    for name, (mu, sd, c) in PROFILES.items():
        mu = np.array(mu)[perm]
        slope = c * mu / sd ** 2          # coefficient on the (derived) feature
        const = -c * mu ** 2 / (2 * sd ** 2)
        b += const
        if name == "ln_area":
            W0[:, idx["area_um2"]] += slope * la_lin
            b += slope * la_const
            for j, d in enumerate(la_hinge):
                W2[:, j] += slope * d
        elif name == "dark_blobs_cap":
            W0[:, idx["dark_blobs"]] += slope
            W2[:, H - 1] += -slope
        else:
            W0[:, idx[name]] += slope

    b += (np.log(PRIOR / PRIOR.sum()) + RARE_BOOST)[perm]

    # centre the logits (softmax/argmax invariant) for readability
    shift = b.mean()
    b = b - shift
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
