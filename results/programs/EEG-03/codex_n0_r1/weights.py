import numpy as np


def build(features, classes):
    """Hand-set, bounded contralateral ERD evidence; no fitting or calibration."""
    idx = {name: i for i, name in enumerate(features)}
    left = classes.index("left_fist")
    right = classes.index("right_fist")

    # Mu is the main hand-imagery rhythm; beta supplies complementary evidence.
    # Scale each contrast by a substantial, physiologically plausible ERD in dB.
    bands = (("mu", 0.625, 6.0), ("beta", 0.375, 4.0))
    # C3/C4 lie nearest the hand areas; posterior and frontal sites add support.
    pairs = (("C3", "C4", 0.625),
             ("CP3", "CP4", 0.250),
             ("FC3", "FC4", 0.125))

    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((12, len(features)), dtype=np.float64)
    b1 = np.zeros(12, dtype=np.float64)
    W2 = np.zeros((len(classes), 12), dtype=np.float64)

    h = 0
    for band, band_weight, cap_db in bands:
        for lsite, rsite, site_weight in pairs:
            column = idx[f"{band}_{lsite}_minus_{rsite}_erd_db"]
            weight = band_weight * site_weight

            # clip(d / cap_db, -1, 1) = relu(d / cap_db + 1)
            #                            - relu(d / cap_db - 1) - 1.
            W1[h:h + 2, column] = 1.0 / cap_db
            b1[h:h + 2] = (1.0, -1.0)
            W2[left, h:h + 2] = (weight, -weight)
            W2[right, h:h + 2] = (-weight, weight)
            b[left] -= weight
            b[right] += weight
            h += 2

    # Positive left-minus-right ERD means stronger suppression on the right,
    # which is evidence for imagining the LEFT hand. Negative supports RIGHT.
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
