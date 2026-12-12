"""Hand-written early embryonic lethality score; no training or data access.

Cellular essentiality supplies the main signal. Adult expression and paralogue
count supply weaker biological priors. See FINAL.md for the development record.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    early = classes.index("before_e9_5")
    later = classes.index("later_window")
    score_weights = np.zeros(len(features), dtype=np.float64)
    score_weights[idx["avana_crispr_mean"]] = -1.0
    # Adult expression is a weak indicator of general cellular demand and
    # proliferation, not a measurement of expression in the embryo.
    auxiliary = {
        "log1p_tpm_brain_cortex": -0.12,
        "log1p_tpm_transformed_fibroblasts": 0.16,
        "log1p_tpm_ovary": 0.08,
        "log1p_tpm_testis": 0.03,
        # Duplicate genes can buffer loss of an early cellular function.
        "log1p_paralogues_30aa": -0.10,
    }
    for name, weight in auxiliary.items():
        score_weights[idx[name]] = weight
    # Transcript length and measurement masks carry no direct timing weight.
    # Median-imputed expression contributes its near-typical panel values.
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[early] = 0.5 * score_weights
    W0[later] = -0.5 * score_weights
    # Symmetric logits make the early-minus-later score equal to the stated
    # linear expression, with a fixed zero intercept rather than calibration.
    return {"W0": W0, "b": np.zeros(len(classes), dtype=np.float64)}
