import numpy as np

# Hand-set linear model. Each term is weight * (x - centre) / scale, where
#   centre ~ the value midway between typical benign and typical malignant lesions,
#   scale  ~ a typical spread of the input across lesions (about one SD),
#   weight ~ how strongly, from pathology knowledge, the measurement marks malignancy.
# Malignant nuclei are larger (radius/perimeter/area, esp. of the largest nuclei),
# more hyperchromatic / heterogeneous in chromatin (texture), more irregular in
# outline (concavity, concave points, compactness), and more variable in size
# (pleomorphism -> larger standard errors of radius/area).
TERMS = {
    # feature:               (centre, scale, weight)
    "concave_points_worst":  (0.128, 0.066, 1.5),
    "concave_points_mean":   (0.055, 0.039, 0.7),
    "concavity_worst":       (0.30,  0.21,  0.5),
    "concavity_mean":        (0.10,  0.08,  0.3),
    "compactness_worst":     (0.27,  0.16,  0.2),
    "radius_worst":          (17.0,  4.8,   0.9),
    "perimeter_worst":       (113.0, 33.6,  0.6),
    "area_worst":            (950.0, 570.0, 0.5),
    "radius_mean":           (14.5,  3.5,   0.3),
    "texture_worst":         (26.4,  6.1,   0.9),
    "texture_mean":          (19.7,  4.3,   0.3),
    "smoothness_worst":      (0.135, 0.023, 0.5),
    "symmetry_worst":        (0.295, 0.062, 0.4),
    "radius_se":             (0.45,  0.28,  0.5),
    "area_se":               (45.0,  45.0,  0.3),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("malignant")
    w = np.zeros(len(features))
    bias = 0.0
    for f, (c, s, wt) in TERMS.items():
        w[idx[f]] += wt / s
        bias -= wt * c / s
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    W0[pos] = w
    b[pos] = bias
    return {"W0": W0, "b": b}
