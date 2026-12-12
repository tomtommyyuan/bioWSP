import numpy as np

# Prior knowledge of WDBC-style nuclear morphometry: approximate class means
# (benign, malignant) and overall spread (sd) of the features that carry the
# diagnosis, plus a hand-chosen importance weight in standard-deviation units.
#   feature: (benign_mean, malignant_mean, sd, weight)
PRIOR = {
    # shape irregularity: concave indentations of the nuclear contour
    "concave_points_worst": (0.0744, 0.182, 0.0657, 1.00),
    "concave_points_mean":  (0.0257, 0.088, 0.0388, 0.40),
    "concavity_worst":      (0.166, 0.451, 0.209, 0.25),
    # nuclear size (enlarged nuclei; the largest nuclei of the image)
    "radius_worst":         (13.38, 21.13, 4.83, 0.50),
    "perimeter_worst":      (87.0, 141.4, 33.6, 0.30),
    "area_worst":           (559.0, 1422.0, 569.0, 0.30),
    # pleomorphism: variability of size between nuclei
    "area_se":              (21.1, 72.7, 45.5, 0.30),
    "radius_se":            (0.284, 0.609, 0.277, 0.15),
    # chromatin: variation of grey levels (hyperchromasia / coarse chromatin)
    "texture_worst":        (23.5, 29.3, 6.15, 0.60),
    "texture_mean":         (17.9, 21.6, 4.30, 0.15),
    # local contour roughness and asymmetry
    "smoothness_worst":     (0.125, 0.145, 0.0228, 0.40),
    "symmetry_worst":       (0.270, 0.324, 0.0619, 0.25),
}

# Features whose standardized contribution is capped at +CAP sd, so that a
# single heavy-tailed outlier (huge s.e. or area) cannot dominate the ranking.
CAPPED = ["area_se", "radius_se", "area_worst"]
CAP = 3.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    mal = classes.index("malignant")
    ben = classes.index("benign")
    D = len(features)

    W0 = np.zeros((2, D))
    b = np.zeros(2)

    # Linear score: sum_i w_i * (x_i - midpoint_i) / sd_i
    bias = 0.0
    for f, (mb, mm, sd, w) in PRIOR.items():
        mid = 0.5 * (mb + mm)
        W0[mal, idx[f]] += w / sd
        bias -= w * mid / sd
    # Benign nuclei are tighter than malignant ones: move threshold slightly
    # toward benign so that the prediction cut-off sits near the class boundary.
    bias += 0.3
    b[mal] = bias

    # Hidden layer: relu(z - CAP) for the capped features, subtracted back,
    # turning w*z into w*min(z, CAP) (z measured from the overall centre).
    H = len(CAPPED)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, f in enumerate(CAPPED):
        mb, mm, sd, w = PRIOR[f]
        centre = mb + 0.37 * (mm - mb)  # approx overall mean (37% malignant)
        W1[h, idx[f]] = 1.0 / sd
        b1[h] = -centre / sd - CAP
        W2[mal, h] = -w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
