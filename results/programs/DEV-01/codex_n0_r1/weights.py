"""Hand-written biological priors for timing among lethal mouse knockouts.

No parameters are learned. The two logits are symmetric around zero, so their
difference is the early-lethality score described by the constants below.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    early = cls["before_e9_5"]
    later = cls["later_window"]
    if len(features) != 9 or len(idx) != 9:
        raise ValueError("Expected nine distinct input features")
    if len(classes) != 2 or len(cls) != 2:
        raise ValueError("Expected the two lethal-window classes")

    direct = np.zeros(len(features), dtype=np.float64)
    offset = -0.10
    hidden_rows = []
    hidden_biases = []
    hidden_coefficients = []

    def unit(terms, bias, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_coefficients.append(coefficient)

    def masked_clip(name, mask, limit, coefficient):
        # For m in {0, 1}:
        # relu(x + L*m) - relu(x - L*m) - L*m
        # is clip(x, -L, L) when measured, and exactly zero when missing.
        unit({name: 1.0, mask: limit}, 0.0, coefficient)
        unit({name: 1.0, mask: -limit}, 0.0, -coefficient)
        direct[idx[mask]] -= coefficient * limit

    # Cell-autonomous growth defects are the principal evidence for an early
    # requirement. The sign is negative: larger Avana scores mean LESS essential.
    avana = "avana_crispr_mean"
    direct[idx[avana]] = -1.65
    # Preserve monotonicity, with less influence from assay extremes. Slopes
    # are -1.10 below -2, -1.65 in the middle, and -0.65 above +0.8.
    unit({avana: -1.0}, -2.0, -0.55)
    unit({avana: 1.0}, -0.8, 1.00)

    # Weak evidence for general cellular activity and proliferative machinery.
    # The cortex term supplies a small penalty for a cortex-biased adult profile;
    # equally increased expression across all four tissues is still positive.
    panel = "measured_adult_tpm_panel"
    masked_clip("log1p_tpm_brain_cortex", panel, 2.0, -0.12)
    masked_clip("log1p_tpm_transformed_fibroblasts", panel, 2.0, 0.30)
    masked_clip("log1p_tpm_ovary", panel, 2.0, 0.15)
    masked_clip("log1p_tpm_testis", panel, 2.0, 0.08)

    # Redundancy can defer the first lethal requirement. Counts are an imperfect
    # proxy for functional compensation, so cap their effect at high counts.
    paralogs = "log1p_paralogues_30aa"
    lower, upper, coefficient = -0.66, 2.0, -0.25
    unit({paralogs: 1.0}, -lower, coefficient)
    unit({paralogs: 1.0}, -upper, -coefficient)
    offset += coefficient * lower

    # Shorter transcripts modestly favor compact, basic cellular machinery;
    # long transcripts weakly favor later specialized developmental functions.
    masked_clip(
        "log1p_transcript_length_max",
        "measured_transcript_length",
        2.5,
        -0.22,
    )

    hidden = np.asarray(hidden_coefficients, dtype=np.float64)
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    w2 = np.zeros((2, len(hidden)), dtype=np.float64)
    w0[early], w0[later] = 0.5 * direct, -0.5 * direct
    b[early], b[later] = 0.5 * offset, -0.5 * offset
    w2[early], w2[later] = 0.5 * hidden, -0.5 * hidden
    return {
        "W0": w0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
