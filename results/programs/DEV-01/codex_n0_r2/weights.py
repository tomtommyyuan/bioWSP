"""Hand-set biological priors for embryonic lethal timing; no fitting."""

import numpy as np


def build(features, classes):
    """Return a bounded additive score encoded by a single ReLU layer."""
    idx = {name: i for i, name in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    if len(idx) != len(features) or len(cls) != len(classes):
        raise ValueError("Feature and class names must be unique")
    if set(cls) != {"later_window", "before_e9_5"}:
        raise ValueError("Unexpected classes")

    n = len(features)
    direct = np.zeros(n, dtype=np.float64)
    intercept = -0.10  # Approximately the supplied 108:119 early:later odds.
    hidden_rows = []
    hidden_biases = []
    hidden_weights = []

    def bounded_term(coefficients, weight, lower, upper, mask=None):
        """Add weight * clip(u, lower, upper), optionally gated by a mask.

        For a binary measurement mask m, the identity
          relu(u - lower*m) - relu(u - upper*m) + lower*m
        is clip(u, lower, upper) when measured and exactly zero otherwise.
        """
        nonlocal intercept
        vector = np.zeros(n, dtype=np.float64)
        for name, coefficient in coefficients.items():
            vector[idx[name]] = coefficient
        low_row = vector.copy()
        high_row = vector.copy()
        if mask is None:
            low_bias, high_bias = -lower, -upper
            intercept += weight * lower
        else:
            mask_index = idx[mask]
            low_row[mask_index] -= lower
            high_row[mask_index] -= upper
            direct[mask_index] += weight * lower
            low_bias = high_bias = 0.0
        hidden_rows.extend((low_row, high_row))
        hidden_biases.extend((low_bias, high_bias))
        hidden_weights.extend((weight, -weight))

    # Ubiquitous proliferation dependency is the dominant timing clue.
    # Neither extreme dependency nor positive growth scores extrapolate forever.
    bounded_term({"avana_crispr_mean": 1.0}, -1.50, -2.50, 0.80)

    # Redundancy and long transcripts provide modest, independent timing priors.
    bounded_term({"log1p_paralogues_30aa": 1.0}, -0.25, -0.70, 2.50)
    bounded_term(
        {"log1p_transcript_length_max": 1.0},
        -0.30,
        -2.00,
        2.00,
        "measured_transcript_length",
    )

    # Adult expression is only an indirect proxy for broad cellular activity.
    # Averaging avoids counting four correlated tissues as separate strong clues.
    bounded_term(
        {
            "log1p_tpm_brain_cortex": 0.25,
            "log1p_tpm_transformed_fibroblasts": 0.25,
            "log1p_tpm_ovary": 0.25,
            "log1p_tpm_testis": 0.25,
        },
        0.30,
        -1.50,
        1.50,
        "measured_adult_tpm_panel",
    )
    # Relative fibroblast expression modestly favors general cellular functions;
    # relative cortex expression modestly favors later specialized functions.
    bounded_term(
        {
            "log1p_tpm_transformed_fibroblasts": 1.0,
            "log1p_tpm_brain_cortex": -1.0,
        },
        0.30,
        -2.00,
        2.00,
        "measured_adult_tpm_panel",
    )

    # Symmetric logits make the requested early-minus-later difference the score.
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    for name, sign in (("before_e9_5", 0.5), ("later_window", -0.5)):
        row = cls[name]
        W0[row] = sign * direct
        b[row] = sign * intercept
        W2[row] = sign * np.asarray(hidden_weights, dtype=np.float64)

    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
