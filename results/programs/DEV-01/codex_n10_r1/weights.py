import numpy as np


def build(features, classes):
    """Return fixed weights for early versus later embryonic lethality.

    With binary expression mask m, the early-minus-later score is
        -1.5 * avana - 0.2 * paralogues
        + m * clip(0.25 * (fibroblasts - cortex), -0.6, 0.6).
    All coefficients are hand specified; build performs no fitting or I/O.
    """
    idx = {name: i for i, name in enumerate(features)}
    early = classes.index('before_e9_5')
    later = classes.index('later_window')

    # Cellular essentiality is the strongest biological prior. Redundancy has
    # a smaller effect because sequence similarity need not imply compensation.
    score_weights = np.zeros(len(features), dtype=np.float64)
    score_weights[idx['avana_crispr_mean']] = -1.5
    score_weights[idx['log1p_paralogues_30aa']] = -0.20

    # This is a contrast of standardized adult-expression channels, not embryo
    # expression or a raw TPM ratio. Keep its contribution small and bounded.
    expression_weights = np.zeros(len(features), dtype=np.float64)
    expression_weights[idx['log1p_tpm_transformed_fibroblasts']] = 0.25
    expression_weights[idx['log1p_tpm_brain_cortex']] = -0.25
    bound = 0.60
    mask_idx = idx['measured_adult_tpm_panel']

    # relu(t + bound*m) - relu(t - bound*m) - bound*m equals
    # clip(t, -bound, bound) when m=1 and exactly zero when m=0.
    score_weights[mask_idx] = -bound
    W1 = np.stack((expression_weights.copy(), expression_weights.copy()))
    W1[0, mask_idx] = bound
    W1[1, mask_idx] = -bound

    # Symmetric class logits make logits[early] - logits[later] the score.
    W2 = np.zeros((len(classes), 2), dtype=np.float64)
    W2[early] = np.array([1.0, -1.0]) / 2.0
    W2[later] = -W2[early]
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[early] = score_weights / 2.0
    W0[later] = -score_weights / 2.0

    # Ovary, testis, transcript length and its mask have zero weight.
    return {
        'W0': W0, 'b': np.zeros(len(classes), dtype=np.float64),
        'W1': W1, 'b1': np.zeros(2, dtype=np.float64), 'W2': W2,
    }
