import numpy as np


def build(features, classes):
    """Hand-set model: score = logit[before_e9_5] - logit[later_window].

    Early (pre-E9.5) lethality is dominated by loss of core cellular machinery
    (ribosome, spliceosome, replication, transcription, proteasome, mitosis):
    genes that are essential in cultured cells, broadly / housekeeping expressed,
    short transcripts and with few paralogues. Later lethality is enriched for
    developmental regulators, signalling and tissue-specific genes: non-essential
    in cell lines, long transcripts, paralogue-buffered, often neural-biased.
    """
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    early, late = ci["before_e9_5"], ci["later_window"]
    d = len(features)

    w = np.zeros(d)
    w[idx["avana_crispr_mean"]] = -1.0                 # more negative = essential = early
    w[idx["log1p_tpm_transformed_fibroblasts"]] = 0.30  # proliferating-cell / housekeeping expression
    w[idx["log1p_tpm_testis"]] = 0.15                   # testis: high for cell-cycle/RNA machinery
    w[idx["log1p_tpm_ovary"]] = 0.05
    w[idx["log1p_tpm_brain_cortex"]] = -0.25            # neural-biased genes tend to act later
    w[idx["log1p_paralogues_30aa"]] = -0.30             # redundancy delays / softens phenotype
    w[idx["log1p_transcript_length_max"]] = -0.20       # long genes: developmental regulators
    # masks: no clear biological signal; leave at 0

    W0 = np.zeros((2, d))
    W0[early] = w / 2
    W0[late] = -w / 2
    b = np.zeros(2)

    # Hidden layer: extra emphasis on strongly cell-essential genes (left tail of
    # the CRISPR score), which nearly always die peri-implantation.
    H = 1
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W1[0, idx["avana_crispr_mean"]] = -1.0
    b1[0] = -1.0                                         # active when avana < -1 SD
    W2 = np.zeros((2, H))
    W2[early, 0] = 0.3
    W2[late, 0] = -0.3

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
