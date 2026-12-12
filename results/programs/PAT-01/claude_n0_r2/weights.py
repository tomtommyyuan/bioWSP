import numpy as np

# Training-set percentiles from TASK.md: (1st percentile, median, 99th percentile).
PCT = {
    "radius_mean": (8.661, 13.38, 24.48),
    "texture_mean": (10.9, 18.9, 29.41),
    "perimeter_mean": (54.71, 86.34, 165.9),
    "area_mean": (227.1, 552.4, 1809),
    "smoothness_mean": (0.06959, 0.09687, 0.1353),
    "compactness_mean": (0.03532, 0.09462, 0.281),
    "concavity_mean": (0, 0.06181, 0.359),
    "concave_points_mean": (0, 0.03515, 0.1769),
    "symmetry_mean": (0.1242, 0.1794, 0.2585),
    "fractal_dimension_mean": (0.05071, 0.06166, 0.08958),
    "radius_se": (0.1367, 0.3331, 1.292),
    "texture_se": (0.4209, 1.095, 2.861),
    "perimeter_se": (1.021, 2.344, 9.738),
    "area_se": (8.58, 25.03, 191.9),
    "smoothness_se": (0.00332, 0.006515, 0.01743),
    "compactness_se": (0.005409, 0.02065, 0.09219),
    "concavity_se": (0, 0.02572, 0.1212),
    "concave_points_se": (0, 0.01136, 0.03274),
    "symmetry_se": (0.01065, 0.01898, 0.04177),
    "fractal_dimension_se": (0.001024, 0.003299, 0.01228),
    "radius_worst": (9.451, 14.98, 30.92),
    "texture_worst": (15.04, 25.47, 39.18),
    "perimeter_worst": (61.08, 97.67, 211.6),
    "area_worst": (272, 686.5, 3063),
    "smoothness_worst": (0.09121, 0.1324, 0.1892),
    "compactness_worst": (0.05377, 0.2097, 0.7669),
    "concavity_worst": (0, 0.221, 0.8816),
    "concave_points_worst": (0, 0.09975, 0.2747),
    "symmetry_worst": (0.1676, 0.2809, 0.4762),
    "fractal_dimension_worst": (0.05779, 0.08025, 0.1337),
}

# Weights on a robust z-scale z = (x - median) / ((p99 - p1) / 4.65).
# Prior knowledge of malignant FNA nuclei: larger (worst radius/perimeter/area),
# more irregular contours (concave points, concavity), coarser/more variable
# chromatin texture, rougher outlines, more size variation between nuclei (se of radius).
# Compactness and fractal dimension are largely redundant with concavity/size once
# those are in, so they get little or no weight.
ZW = {
    "concave_points_worst": 1.0,
    "concave_points_mean": 0.5,
    "concavity_worst": 0.3,
    "concavity_mean": 0.2,
    "radius_worst": 0.6,
    "perimeter_worst": 0.4,
    "area_worst": 0.3,
    "radius_mean": 0.1,
    "texture_worst": 0.5,
    "texture_mean": 0.3,
    "smoothness_worst": 0.35,
    "symmetry_worst": 0.25,
    "radius_se": 0.3,
    "area_se": 0.1,
    "compactness_se": -0.1,
}

# Approximate class means remembered from the WDBC literature (benign, malignant),
# used only to place the decision threshold midway between the classes.
CLASS_MEANS = {
    "concave_points_worst": (0.0744, 0.182),
    "concave_points_mean": (0.0257, 0.088),
    "concavity_worst": (0.166, 0.451),
    "concavity_mean": (0.046, 0.161),
    "radius_worst": (13.38, 21.13),
    "perimeter_worst": (87.0, 141.4),
    "area_worst": (558.9, 1422.0),
    "radius_mean": (12.15, 17.46),
    "texture_worst": (23.5, 29.3),
    "texture_mean": (17.91, 21.6),
    "smoothness_worst": (0.125, 0.1448),
    "symmetry_worst": (0.270, 0.323),
    "radius_se": (0.284, 0.609),
    "area_se": (21.1, 72.7),
    "compactness_se": (0.0214, 0.0323),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    mal = classes.index("malignant")
    ben = classes.index("benign")
    n = len(features)

    w = np.zeros(n)
    c = 0.0
    for f, zw in ZW.items():
        p1, med, p99 = PCT[f]
        s = (p99 - p1) / 4.65
        w[idx[f]] = zw / s
        c -= zw * med / s

    # Threshold: midpoint of the score at the benign and malignant mean profiles.
    sb = sum(w[idx[f]] * CLASS_MEANS[f][0] for f in ZW) + c
    sm = sum(w[idx[f]] * CLASS_MEANS[f][1] for f in ZW) + c
    c -= 0.5 * (sb + sm)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W0[mal] = w
    b[mal] = c
    W0[ben] = 0.0
    b[ben] = 0.0
    return {"W0": W0, "b": b}
