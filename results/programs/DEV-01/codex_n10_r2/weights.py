"""Hand-set biological prior for the timing of lethal mouse knockouts.

The early-minus-later score is
    0.1 - avana
    + clip(-0.15 * paralogues, -0.30, 0.30)
    + measured_tpm * clip(0.30 * (fibroblasts - cortex), -0.45, 0.45).
All continuous inputs are the supplied standardized features. The four ReLU
units implement clipping and masking exactly for the specified binary masks.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    early = classes.index("before_e9_5")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    # A lower Avana score indicates a stronger proliferation defect. Rapidly
    # proliferating early embryos should be especially sensitive to its loss.
    W0[early, idx["avana_crispr_mean"]] = -1.0
    b[early] = 0.1

    rows, offsets, output = [], [], []

    def bounded_term(coefficients, bound, mask=None):
        # clip(t, -B, B) = relu(t+B) - relu(t-B) - B.
        # Replacing B by B*mask also makes an unmeasured term exactly zero.
        term = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            term[idx[name]] = coefficient
        plus, minus = term.copy(), term.copy()
        if mask is None:
            offsets.extend([bound, -bound])
            b[early] -= bound
        else:
            plus[idx[mask]] += bound
            minus[idx[mask]] -= bound
            offsets.extend([0.0, 0.0])
            W0[early, idx[mask]] -= bound
        rows.extend([plus, minus])
        output.extend([1.0, -1.0])

    # Paralogues can buffer loss, but a short sequence match need not imply
    # functional compensation. Limit the influence of this coarse annotation.
    bounded_term({"log1p_paralogues_30aa": -0.15}, 0.30)
    # Relative fibroblast expression is a weak clue to cellular maintenance;
    # cortex enrichment can instead indicate differentiated neural functions.
    # Adult tissue expression is not a measurement of embryonic expression.
    bounded_term(
        {
            "log1p_tpm_brain_cortex": -0.30,
            "log1p_tpm_transformed_fibroblasts": 0.30,
        },
        0.45,
        "measured_adult_tpm_panel",
    )
    # Gonadal expression and transcript length have no direct contribution.
    # Neither measurement mask is itself biological evidence of early death.
    W1 = np.asarray(rows, dtype=np.float64)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[early] = output
    return {
        "W0": W0,
        "b": b,
        "W1": W1,
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
