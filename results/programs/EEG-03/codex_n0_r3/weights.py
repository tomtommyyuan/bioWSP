import numpy as np


def build(features, classes):
    """Hand-set, bounded contralateral ERD evidence; no fitting or calibration."""
    features = list(features)
    classes = list(classes)
    if len(features) != 48 or len(set(features)) != 48:
        raise ValueError("Expected 48 distinct EEG features")
    if len(classes) != 2 or set(classes) != {"left_fist", "right_fist"}:
        raise ValueError("Expected left_fist and right_fist classes")

    idx = {name: i for i, name in enumerate(features)}
    left = classes.index("left_fist")
    right = classes.index("right_fist")

    # Primary hand area, then posterior and anterior sensorimotor neighbours.
    # These are anatomical priors, not estimates from subjects or trials.
    sites = (("C3", "C4", 0.60),
             ("CP3", "CP4", 0.25),
             ("FC3", "FC4", 0.15))
    # Mu has the stronger prior. Beta provides complementary motor evidence.
    # Divisors are fixed, broad physiological dB scales, not fitted statistics.
    bands = (("mu", 0.65, 4.0), ("beta", 0.35, 3.0))

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((12, len(features)), dtype=np.float64)
    b1 = -np.ones(12, dtype=np.float64)
    W2 = np.zeros((2, 12), dtype=np.float64)

    h = 0
    for band, band_weight, scale in bands:
        for left_site, right_site, site_weight in sites:
            j = idx[f"{band}_{left_site}_minus_{right_site}_erd_db"]
            weight = band_weight * site_weight

            # d > 0 means stronger right-hemisphere suppression: left fist.
            # clip(z, -1, 1) = z - relu(z - 1) + relu(-z - 1).
            W0[left, j] = weight / scale
            W0[right, j] = -weight / scale
            W1[h, j] = 1.0 / scale
            W1[h + 1, j] = -1.0 / scale
            W2[left, h] = -weight
            W2[left, h + 1] = weight
            W2[right, h] = weight
            W2[right, h + 1] = -weight
            h += 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
