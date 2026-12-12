import numpy as np

# Hand-set linear model: score = logits[1] - logits[0] = w . x + c
# Rationale (prior knowledge, no fitting):
#  - Genes that die before E9.5 are dominated by core cellular machinery (ribosome, spliceosome,
#    replication, Pol II, proteasome) that is also essential in every proliferating cell line,
#    so a more negative DepMap CRISPR score -> earlier death (strongest signal).
#  - Later-window lethals are enriched for developmental regulators / signalling genes acting in
#    specific organs (heart, vasculature, liver, placenta, neural), which tend to have paralogues
#    (partial redundancy delays the phenotype) and tissue-restricted expression (e.g. brain-high).
#  - Ubiquitous, high expression in proliferating cells (transformed fibroblasts) and in germline
#    tissues (testis/ovary, rich in housekeeping and cell-cycle genes) points to housekeeping roles.
#  - Long transcripts are typical of large signalling/adhesion/neuronal genes -> mildly later.
WEIGHTS = {
    "avana_crispr_mean": -1.0,
    "log1p_tpm_brain_cortex": -0.30,
    "log1p_tpm_transformed_fibroblasts": 0.30,
    "log1p_tpm_ovary": 0.10,
    "log1p_tpm_testis": 0.15,
    "log1p_paralogues_30aa": -0.50,
    "log1p_transcript_length_max": -0.10,
    "measured_adult_tpm_panel": 0.0,
    "measured_transcript_length": 0.0,
}
BIAS = 0.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for f, w in WEIGHTS.items():
        W0[cidx["before_e9_5"], idx[f]] = w
    b[cidx["before_e9_5"]] = BIAS
    return {"W0": W0, "b": b}
