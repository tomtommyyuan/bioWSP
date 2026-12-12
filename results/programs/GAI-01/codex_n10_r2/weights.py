"""Hand-written gait score; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    coefficients = np.zeros(len(features), dtype=np.float64)
    for side in ("left", "right"):
        coefficients[idx[side + "_stride_mean_s"]] = 0.30
        coefficients[idx[side + "_stride_cv"]] = 0.30
        coefficients[idx[side + "_stance_fraction"]] = 0.75
    coefficients[idx["stride_time_asymmetry"]] = 0.10
    coefficients[idx["stance_fraction_asymmetry"]] = 0.20

    # Equal and opposite logits make their difference the intended score.
    direction = np.array(
        [0.5 if name == "parkinsons" else -0.5 for name in classes],
        dtype=np.float64,
    )
    # Strong loading imbalance can reflect asymmetric motor involvement.
    load_difference = np.zeros(len(features), dtype=np.float64)
    load_difference[idx["left_normalized_mean_load"]] = 0.50
    load_difference[idx["right_normalized_mean_load"]] = -0.50

    return {
        "W0": direction[:, None] * coefficients[None, :],
        "b": direction * np.log(58.0 / 41.0),
        "W1": np.stack((load_difference, -load_difference)),
        "b1": np.array([-1.0, -1.0], dtype=np.float64),
        "W2": direction[:, None] * np.array([[0.25, 0.25]]),
    }
