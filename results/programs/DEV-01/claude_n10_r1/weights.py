import numpy as np


def build(features, classes):
    """Hand-set model: score = evidence that a lethal knockout dies before E9.5.

    Early (pre-E9.5) deaths are dominated by core cell-essential machinery
    (ribosome, spliceosome, replication, proteasome, transcription), whose loss
    stops the rapidly dividing epiblast. Later deaths are dominated by
    tissue/organ-specific developmental genes (heart, vasculature, placenta,
    liver haematopoiesis, neural), which are not cell-essential, are often
    buffered by paralogues, and tend to have long transcripts and neural bias.
    """
    idx = {f: i for i, f in enumerate(features)}
    early = classes.index("before_e9_5")
    d = len(features)

    w = np.zeros(d)
    # Cell-line essentiality: lower (more negative) CRISPR score -> earlier death.
    w[idx["avana_crispr_mean"]] = -1.0
    # Paralogue redundancy -> milder/later phenotypes.
    w[idx["log1p_paralogues_30aa"]] = -0.35
    # Long transcripts: signalling/structural developmental genes -> later.
    w[idx["log1p_transcript_length_max"]] = -0.2
    # Adult cortex-biased expression: neural/tissue-specific genes -> later.
    w[idx["log1p_tpm_brain_cortex"]] = -0.25
    # Broad housekeeping expression in proliferating cells -> earlier.
    w[idx["log1p_tpm_transformed_fibroblasts"]] = 0.15
    # Testis expression tracks proliferation/meiosis/housekeeping machinery.
    w[idx["log1p_tpm_testis"]] = 0.15
    w[idx["log1p_tpm_ovary"]] = 0.0

    # Hinge: strongly essential genes (CRISPR well below typical) are almost
    # always early-lethal; add extra weight beyond a threshold.
    W1 = np.zeros((1, d))
    W1[0, idx["avana_crispr_mean"]] = -1.0
    b1 = np.array([-0.5])  # active when standardized score < -0.5
    W2 = np.zeros((2, 1))
    W2[early, 0] = 0.7

    W0 = np.zeros((2, d))
    W0[early] = w
    b = np.zeros(2)
    # Centre roughly on the typical training gene (crispr +0.33, paralogs -0.66).
    b[early] = 0.33 * 1.0 - 0.66 * 0.35
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
