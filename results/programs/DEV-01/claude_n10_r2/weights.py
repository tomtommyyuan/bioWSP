import numpy as np

# Hand-set linear model: score = logit(before_e9_5) - logit(later_window).
# Rationale (prior knowledge, no fitting):
#  - Genes whose loss kills proliferating cells (core cellular machinery:
#    ribosome, spliceosome, replication, proteasome, RNA pol) kill the embryo
#    at peri-implantation / gastrulation, when cell number expands fastest.
#    -> a more negative Avana CRISPR score pushes toward early death.
#  - Housekeeping genes are broadly and highly expressed, notably in
#    proliferating cultured fibroblasts and in testis (mitotic/meiotic
#    machinery); genes that are cortex-enriched tend to be tissue-specific
#    regulators whose loss acts later in organogenesis.
#  - Paralogues give redundancy: partial compensation delays the phenotype.
#  - Very long transcripts mark large signalling / adhesion / chromatin
#    regulators that more often act in organogenesis (mid-gestation, heart,
#    vasculature), while core machinery genes are typically short.
WEIGHTS = {
    "avana_crispr_mean": -1.0,
    "log1p_tpm_brain_cortex": -0.15,
    "log1p_tpm_transformed_fibroblasts": 0.30,
    "log1p_tpm_ovary": 0.10,
    "log1p_tpm_testis": 0.15,
    "log1p_paralogues_30aa": -0.30,
    "log1p_transcript_length_max": -0.20,
    "measured_adult_tpm_panel": 0.0,
    "measured_transcript_length": 0.0,
}
BIAS = 0.1


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    pos = cidx["before_e9_5"]
    for name, w in WEIGHTS.items():
        W0[pos, idx[name]] = w
    b[pos] = BIAS
    return {"W0": W0, "b": b}
