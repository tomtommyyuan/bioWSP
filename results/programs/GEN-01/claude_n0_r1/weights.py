import numpy as np

# Hand-set model: haploinsufficient (HI) genes vs dosage-sensitivity-unlikely genes, from adult
# tissue expression only. Score = logits[1] - logits[0]; all weights live in logits[1].
#
# Prior knowledge used:
#  * HI genes are mostly transcription factors, chromatin regulators, signalling / developmental
#    genes, synaptic and ion-channel genes: broadly expressed at moderate levels, often enriched in
#    brain, rarely confined to one adult tissue.
#  * Genes where healthy people carry LoF alleles (dosage unlikely) are enriched for tissue-restricted
#    effector genes: liver/plasma enzymes, blood/immune genes, testis-specific genes, secreted
#    digestive enzymes, skin/keratinocyte genes, and generally lowly / narrowly expressed genes.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    names = list(features)

    def has(name, *keys):
        return any(k in name for k in keys)

    brain = [i for i, f in enumerate(names) if "brain_" in f]
    mean_vec = np.full(n, 1.0 / n)
    brain_vec = np.zeros(n)
    brain_vec[brain] = 1.0 / len(brain)

    # ---------------- linear part ----------------
    w_lin = 0.30 * mean_vec                    # overall expression level
    w_lin = w_lin + 0.35 * (brain_vec - mean_vec)   # brain enrichment relative to own mean
    # tissue-specific linear nudges (relative to gene's own mean expression)
    nudges = {
        "whole_blood": -0.25,
        "liver": -0.20,
        "testis": -0.10,
        "pancreas": -0.10,
        "cells_ebv_transformed_lymphocytes": -0.10,
        "spleen": -0.10,
        "cells_cultured_fibroblasts": +0.10,
        "pituitary": +0.05,
    }
    for key, w in nudges.items():
        for i, f in enumerate(names):
            if key in f:
                v = np.zeros(n)
                v[i] = 1.0
                w_lin = w_lin + w * (v - mean_vec)

    # ---------------- hidden layer: specificity spikes + low overall expression ----------------
    rows, b1, w2 = [], [], []
    for i, f in enumerate(names):
        # unit fires when tissue i is far above the gene's own mean across tissues
        r = -mean_vec.copy()
        r[i] += 1.0
        rows.append(r)
        b1.append(-1.0)
        if "brain_" in f:
            pen = 0.10          # brain-restricted genes are often HI (neuronal genes)
        elif has(f, "heart_", "muscle_skeletal", "artery_", "pituitary", "nerve_tibial"):
            pen = 0.45
        elif has(f, "testis", "liver", "whole_blood", "pancreas", "spleen",
                 "cells_ebv", "stomach", "skin_", "esophagus_mucosa", "minor_salivary",
                 "small_intestine", "colon_transverse", "kidney_cortex", "adrenal"):
            pen = 0.80
        else:
            pen = 0.60
        w2.append(-pen)
    # low overall expression unit
    rows.append(-mean_vec.copy())
    b1.append(-0.6)
    w2.append(-0.8)
    # very high whole-blood expression in absolute terms (immune effector genes)
    r = np.zeros(n)
    r[idx["log1p_tpm_whole_blood"]] = 1.0
    rows.append(r)
    b1.append(-1.2)
    w2.append(-0.4)

    W1 = np.array(rows)
    b1 = np.array(b1)
    H = W1.shape[0]
    W2 = np.zeros((2, H))
    W2[1] = np.array(w2)

    W0 = np.zeros((2, n))
    W0[1] = w_lin
    b = np.array([0.0, 1.5])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
