import numpy as np

# Spread of each input over the training records, from TASK.md: (1st percentile, 99th percentile).
# (p99 - p1) / 4.65 approximates one standard deviation, so each input is put on a common scale.
P = {
    "radius_mean": (8.661, 24.48), "texture_mean": (10.9, 29.41), "perimeter_mean": (54.71, 165.9),
    "area_mean": (227.1, 1809), "smoothness_mean": (0.06959, 0.1353), "compactness_mean": (0.03532, 0.281),
    "concavity_mean": (0, 0.359), "concave_points_mean": (0, 0.1769), "symmetry_mean": (0.1242, 0.2585),
    "fractal_dimension_mean": (0.05071, 0.08958),
    "radius_se": (0.1367, 1.292), "texture_se": (0.4209, 2.861), "perimeter_se": (1.021, 9.738),
    "area_se": (8.58, 191.9), "smoothness_se": (0.00332, 0.01743), "compactness_se": (0.005409, 0.09219),
    "concavity_se": (0, 0.1212), "concave_points_se": (0, 0.03274), "symmetry_se": (0.01065, 0.04177),
    "fractal_dimension_se": (0.001024, 0.01228),
    "radius_worst": (9.451, 30.92), "texture_worst": (15.04, 39.18), "perimeter_worst": (61.08, 211.6),
    "area_worst": (272, 3063), "smoothness_worst": (0.09121, 0.1892), "compactness_worst": (0.05377, 0.7669),
    "concavity_worst": (0, 0.8816), "concave_points_worst": (0, 0.2747), "symmetry_worst": (0.1676, 0.4762),
    "fractal_dimension_worst": (0.05779, 0.1337),
}

# Approximate typical value in benign and in malignant aspirates (prior knowledge of this data set /
# breast cytology: malignant nuclei are larger, more irregular and concave, and more coarsely textured),
# and the weight per standard deviation given to that input.
# feature: (benign typical, malignant typical, weight)
SPEC = {
    # nuclear size: the strongest single signal; spread across the correlated size measures
    "radius_worst": (13.4, 21.1, 0.55),
    "perimeter_worst": (87.0, 141.4, 0.6),
    "area_worst": (559, 1422, 0.45),
    "radius_mean": (12.15, 17.46, 0.2),
    "perimeter_mean": (78.1, 115.4, 0.2),
    "area_mean": (463, 978, 0.15),
    # variability of size between nuclei (pleomorphism)
    "radius_se": (0.284, 0.609, 0.15),
    "perimeter_se": (2.00, 4.32, 0.1),
    "area_se": (21.1, 72.7, 0.25),
    # contour concavity: the strongest shape signal
    "concave_points_worst": (0.0744, 0.182, 1.0),
    "concave_points_mean": (0.0257, 0.088, 0.6),
    "concavity_worst": (0.166, 0.451, 0.3),
    "concavity_mean": (0.046, 0.161, 0.25),
    "concave_points_se": (0.0099, 0.0151, 0.0),
    # chromatin texture (grey-level variation)
    "texture_worst": (23.5, 29.3, 0.6),
    "texture_mean": (17.9, 21.6, 0.3),
    # boundary irregularity, asymmetry
    "smoothness_worst": (0.125, 0.145, 0.35),
    "smoothness_mean": (0.0925, 0.103, 0.1),
    "symmetry_worst": (0.270, 0.324, 0.3),
    "symmetry_mean": (0.174, 0.193, 0.05),
    "compactness_worst": (0.183, 0.375, 0.1),
    "compactness_mean": (0.080, 0.145, 0.0),
    # given size and concavity, these carry little or slightly reversed signal; small weights
    "compactness_se": (0.0214, 0.0323, -0.15),
    "fractal_dimension_se": (0.0036, 0.0041, -0.05),
    "fractal_dimension_worst": (0.0794, 0.0915, 0.05),
}

# Overall shift (in weighted-SD units) so that score > 0 roughly at the class boundary.
OFFSET = 0.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    m = classes.index("malignant")
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for f, (mu0, mu1, w) in SPEC.items():
        lo, hi = P[f]
        sd = (hi - lo) / 4.65
        mid = 0.5 * (mu0 + mu1)
        W0[m, idx[f]] += w / sd
        b[m] -= w * mid / sd
    b[m] += OFFSET
    return {"W0": W0, "b": b}
