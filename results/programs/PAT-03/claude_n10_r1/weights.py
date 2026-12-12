import numpy as np

# Structure
#   * epithelial vs lymphocyte: hand-set diagonal linear discriminant (Gaussian class densities with a
#     shared per-feature spread), from cytology: lymphocytes small, round, dark; epithelial larger, paler.
#   * macrophage is a "rule" class: its logit is a copy of the epithelial logit plus a bonus made from
#     two hidden ReLU units forming a step on area, minus a margin, so it wins whenever area > MAC_AREA.
#   * neutrophil is never predicted (no signature that was specific enough was found; see FINAL.md).
# Nothing here is fitted: the numbers are prior knowledge of H&E cytology at 40x; the size threshold
# and the blob/bias settings were chosen by comparing a handful of hand-written variants on dev.

PROTO = {
    #  feature           epi    lym    sd     alpha
    "minor_axis_um":   (6.0,   4.3,   1.1,   1.0),
    "major_axis_um":   (8.8,   5.6,   1.9,   0.6),
    "area_um2":        (42.0,  19.0,  14.0,  0.3),
    "eccentricity":    (0.68,  0.55,  0.15,  0.5),
    "solidity":        (0.955, 0.966, 0.020, 0.8),
    "circularity":     (0.89,  0.93,  0.07,  0.4),
    "h_od_mean":       (0.46,  0.62,  0.17,  0.8),
    "h_od_sd":         (0.19,  0.17,  0.06,  0.5),
    "e_od_mean":       (0.11,  0.10,  0.05,  0.4),
    "h_od_gradient":   (0.40,  0.45,  0.15,  0.3),
    "dark_fraction":   (0.47,  0.52,  0.12,  0.3),
    "dark_blobs":      (1.50,  1.10,  0.55,  0.8),
    "dark_contrast":   (0.30,  0.31,  0.12,  0.5),
    "ring_h_od_mean":  (0.21,  0.22,  0.10,  0.5),
    "ring_e_od_mean":  (0.10,  0.08,  0.05,  0.5),
}

EPI_BIAS = 0.3  # log-odds shift of the epithelial/lymphocyte boundary toward epithelial

MAC_AREA = 100.0  # square micrometres; macrophage outlines are far larger than most epithelial nuclei

M = 1000.0  # size of one satisfied condition, far above any epi-lym logit gap

# Rules: class -> (class whose logit is copied, list of conditions (combo, ">" or "<", threshold, sharpness))
# combo is {feature: coefficient}; the step goes 0 -> 1 over 1/sharpness units of the combo.
RULES = {
    "macrophage": ("epithelial", [({"area_um2": 1.0}, ">", MAC_AREA, 2.0)]),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: k for k, c in enumerate(classes)}
    C, F = len(classes), len(features)
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    for f, (me, ml, sd, alpha) in PROTO.items():
        j = idx[f]
        for c, mu in (("epithelial", me), ("lymphocyte", ml)):
            W0[ci[c], j] = alpha * mu / sd ** 2
            b[ci[c]] -= alpha * mu ** 2 / (2 * sd ** 2)
    b[ci["epithelial"]] += EPI_BIAS
    # classes without a rule: never predicted (copy of the lymphocyte logit, far below it)
    for c in classes:
        if c not in ("epithelial", "lymphocyte") and c not in RULES:
            W0[ci[c]] = W0[ci["lymphocyte"]]
            b[ci[c]] = b[ci["lymphocyte"]] - 10 * M

    W1, b1, W2 = [], [], []
    for c, (base, conds) in RULES.items():
        k = ci[c]
        W0[k] = W0[ci[base]]
        b[k] = b[ci[base]] - M * (len(conds) - 0.5)
        for combo, op, t, s in conds:
            # step(x>t) = relu(s(x-t)+1) - relu(s(x-t)) ; step(x<t) = relu(s(t-x)+1) - relu(s(t-x))
            sign = 1.0 if op == ">" else -1.0
            for off, wsign in ((1.0, 1.0), (0.0, -1.0)):
                row = np.zeros(F)
                for f, a in combo.items():
                    row[idx[f]] = sign * s * a
                W1.append(row)
                b1.append(-sign * s * t + off)
                col = np.zeros(C)
                col[k] = wsign * M
                W2.append(col)
    out = {"W0": W0, "b": b}
    if W1:
        out["W1"] = np.array(W1)
        out["b1"] = np.array(b1)
        out["W2"] = np.array(W2).T
    return out
