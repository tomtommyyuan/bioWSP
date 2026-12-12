import numpy as np

# Hand-set linear model of malignancy from FNA nuclear features.
# Each term is (feature, centre, spread, weight): the contribution to the malignant logit is
#   weight * (x - centre) / spread
# where `centre` is roughly the midpoint between typical benign and malignant values and
# `spread` is a typical within-population spread, both recalled from what is known about this
# kind of data (malignant nuclei are larger, more irregular / concave, coarser in texture and
# more variable in size).
TERMS = [
    # nuclear size (largest nuclei): strongest single cue
    ("radius_worst",         17.2,   4.5,   1.4),
    # number/extent of concave indentations of the largest nuclei: strongest shape cue
    ("concave_points_worst", 0.128,  0.065, 1.5),
    # chromatin texture (grey-level spread), largest values
    ("texture_worst",        26.4,   6.0,   0.9),
    # contour irregularity
    ("smoothness_worst",     0.135,  0.023, 0.5),
    ("concave_points_mean",  0.057,  0.039, 0.5),
    ("symmetry_worst",       0.295,  0.06,  0.3),
    # variability in nuclear size within the image (pleomorphism)
    ("radius_se",            0.45,   0.28,  0.5),
    ("texture_mean",         19.7,   4.3,   0.3),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    m = classes.index("malignant")
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for name, centre, spread, w in TERMS:
        W0[m, idx[name]] += w / spread
        b[m] -= w * centre / spread
    return {"W0": W0, "b": b}
