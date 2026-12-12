import numpy as np


def build(features, classes):
    """Hand-set, bounded sensorimotor ERD lateralization; no fitting or I/O.

    The right-minus-left logit is a weighted sum of
        clip(-left_minus_right_erd_db / cap_db, -1, 1).
    Contralateral desynchronization therefore favors the correct hand.
    """
    if len(features) != 48 or len(set(features)) != 48:
        raise ValueError("Expected 48 distinct feature names")
    if len(classes) != 2 or set(classes) != {"left_fist", "right_fist"}:
        raise ValueError("Expected left_fist and right_fist classes")

    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    # Physiological design choices, never estimated from data.
    bands = (("mu", 0.65, 4.0), ("beta", 0.35, 3.0))
    sites = (("FC3", "FC4", 0.20),
             ("C3", "C4", 0.50),
             ("CP3", "CP4", 0.30))

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((12, len(features)), dtype=np.float64)
    b1 = -np.ones(12, dtype=np.float64)
    W2 = np.zeros((2, 12), dtype=np.float64)
    direction = np.zeros(2, dtype=np.float64)
    direction[class_idx["right_fist"]] = 0.5
    direction[class_idx["left_fist"]] = -0.5

    h = 0
    for band, band_weight, cap_db in bands:
        for left, right, site_weight in sites:
            j = idx[f"{band}_{left}_minus_{right}_erd_db"]
            weight = band_weight * site_weight
            # t = -(left ERD - right ERD) / cap_db.
            # clip(t, -1, 1) = t - relu(t - 1) + relu(-t - 1).
            W0[:, j] = direction * (-weight / cap_db)
            W1[h, j] = -1.0 / cap_db
            W1[h + 1, j] = 1.0 / cap_db
            W2[:, h] = -direction * weight
            W2[:, h + 1] = direction * weight
            h += 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
