"""A fixed, physiology-informed gait score; no fitting or data access."""

import numpy as np


def build(features, classes):
    """Return weights for logits = W0 @ x + b + W2 @ relu(W1 @ x + b1).

    Coefficients below apply to the Parkinson's-minus-control logit. Each
    contributing standardized input is clipped to [-2, 2] using two ReLUs.
    All constants are hand chosen, not estimated from subject observations.
    """
    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    if len(idx) != len(features) or len(features) != 14:
        raise ValueError("Expected 14 distinct gait features")
    if len(classes) != 2 or set(classes) != {"control", "parkinsons"}:
        raise ValueError("Expected control and parkinsons classes")

    # Bilateral totals: stance 1.10, variability 0.80, stride time 0.20,
    # peak force -0.20. Side-specific effects receive identical weights.
    coefficients = {
        "left_stride_mean_s": 0.10,
        "left_stride_cv": 0.40,
        "left_stance_fraction": 0.55,
        "left_normalized_mean_load": 0.0,
        "left_normalized_force_p95": -0.10,
        "left_normalized_force_iqr": 0.0,
        "right_stride_mean_s": 0.10,
        "right_stride_cv": 0.40,
        "right_stance_fraction": 0.55,
        "right_normalized_mean_load": 0.0,
        "right_normalized_force_p95": -0.10,
        "right_normalized_force_iqr": 0.0,
        "stride_time_asymmetry": 0.10,
        "stance_fraction_asymmetry": 0.25,
    }
    if set(idx) != set(coefficients):
        raise ValueError("Unexpected gait feature names")

    # Splitting the score symmetrically between classes preserves its scale.
    direction = np.zeros(2, dtype=np.float64)
    direction[class_idx["parkinsons"]] = 0.5
    direction[class_idx["control"]] = -0.5
    linear = np.zeros(len(features), dtype=np.float64)
    hidden_rows = []
    hidden_bias = []
    hidden_output = []

    for name, coefficient in coefficients.items():
        if coefficient == 0.0:
            continue
        j = idx[name]
        linear[j] = coefficient

        # clip(x, -2, 2) = x + relu(-2 - x) - relu(x - 2).
        lower = np.zeros(len(features), dtype=np.float64)
        lower[j] = -1.0
        upper = -lower
        hidden_rows.extend((lower, upper))
        hidden_bias.extend((-2.0, -2.0))
        hidden_output.extend((coefficient, -coefficient))

    # The supplied class counts give a prior offset only, not fitted weights.
    # This offset does not affect AUROC and is not probability calibration.
    prior_log_odds = np.log(58.0 / 41.0)
    return {
        "W0": np.outer(direction, linear),
        "b": direction * prior_log_odds,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_bias, dtype=np.float64),
        "W2": np.outer(direction, np.asarray(hidden_output, dtype=np.float64)),
    }
