import numpy as np

# (1st percentile, median, 99th percentile) of each input over the training records, from TASK.md.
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

# Weight per robust z-unit ((x - median) / ((p99 - p1) / 4.65)), from prior knowledge of WDBC:
# malignant nuclei are larger, more irregular (concave points / concavity), darker / more varied
# in texture, and the "worst" (largest three) summaries discriminate best.
ZW = {
    "concave_points_worst": 2.0,
    "concave_points_mean": 1.5,
    "perimeter_worst": 1.2,
    "radius_worst": 1.0,
    "area_worst": 1.0,
    "texture_worst": 1.0,
    "texture_mean": 0.6,
    "concavity_worst": 0.8,
    "concavity_mean": 0.6,
    "smoothness_worst": 0.6,
    "symmetry_worst": 0.5,
    "radius_se": 0.6,
    "area_se": 0.6,
    "perimeter_se": 0.3,
    "radius_mean": 0.5,
    "perimeter_mean": 0.5,
    "area_mean": 0.5,
    "compactness_worst": 0.3,
    "compactness_mean": 0.2,
    "smoothness_mean": 0.2,
    # Given size and concavity, high _se shape irregularity / fractal dimension lean benign.
    "compactness_se": -0.3,
    "fractal_dimension_se": -0.3,
    "fractal_dimension_mean": -0.2,
}

# Class boundary sits above the median (63% of records are benign): ~0.35 z-units on positive features
# (a little below the midpoint of typical benign/malignant profiles, to favour sensitivity).
OFFSET = 0.35


def build(features, classes):
    w = np.zeros(len(features))
    bias = 0.0
    for i, f in enumerate(features):
        if f not in ZW:
            continue
        p1, med, p99 = PCT[f]
        s = (p99 - p1) / 4.65
        z = ZW[f]
        w[i] = z / s
        bias -= z * med / s
        if z > 0:
            bias -= z * OFFSET
    ci = classes.index("malignant")
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    W0[ci] = w
    b[ci] = bias
    return {"W0": W0, "b": b}
