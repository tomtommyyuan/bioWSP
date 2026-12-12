import numpy as np


def build(features, classes):
    """Hand-set model: score = logit(before_e9_5) - logit(later_window).

    Idea: among lethal knockouts, genes that kill before E9.5 are mostly
    cell-essential housekeeping genes (ribosome, spliceosome, replication,
    proteasome, Pol II ...), while later-window genes are mostly
    developmental regulators / organ-specific genes, often with paralogs.
    """
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    n = len(features)

    # direction weights on the score (positive = earlier death)
    s = np.zeros(n)
    s[idx["avana_crispr_mean"]] = -1.0                    # more essential in cell lines -> earlier
    s[idx["log1p_tpm_transformed_fibroblasts"]] = 0.30    # proliferating-cell / housekeeping expression
    s[idx["log1p_tpm_testis"]] = 0.20                     # highly proliferative tissue, housekeeping genes high
    s[idx["log1p_tpm_ovary"]] = 0.05
    s[idx["log1p_tpm_brain_cortex"]] = -0.30              # neural/tissue-specific genes -> later defects
    s[idx["log1p_paralogues_30aa"]] = -0.30               # redundancy / developmental gene families -> later
    s[idx["log1p_transcript_length_max"]] = -0.10         # long genes: signaling/developmental regulators
    # masks: missing values were median-filled; treat as neutral
    s[idx["measured_adult_tpm_panel"]] = 0.0
    s[idx["measured_transcript_length"]] = 0.0

    # centre so the typical training gene (avana +0.33, paralogs -0.66) scores ~0
    bias = 0.33 * 1.0 + (-0.66) * 0.30 + 0.05

    W0 = np.zeros((2, n))
    W0[ci["before_e9_5"]] = 0.5 * s
    W0[ci["later_window"]] = -0.5 * s
    b = np.zeros(2)
    b[ci["before_e9_5"]] = 0.5 * bias
    b[ci["later_window"]] = -0.5 * bias

    # one hidden unit: extra boost for strongly cell-essential genes
    # (avana z below -1, i.e. core-essential tail)
    H = 1
    W1 = np.zeros((H, n))
    W1[0, idx["avana_crispr_mean"]] = -1.0
    b1 = np.array([-1.0])
    W2 = np.zeros((2, H))
    W2[ci["before_e9_5"], 0] = 0.4
    W2[ci["later_window"], 0] = -0.4

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
