import numpy as np


def build(features, classes):
    """Hand-set model: haploinsufficient (HI) vs dosage-sensitivity-unlikely genes from adult expression.

    Ideas (no fitting, all constants chosen by hand):
      * HI genes are mostly regulators (transcription factors, chromatin modifiers, signalling, neuronal and
        connective-tissue genes) that are expressed broadly and/or in brain at moderate levels.
      * "Unlikely" genes are mostly genes with common deletion / LoF polymorphisms in healthy people:
        liver-secreted / detox enzymes (UGT2B17, GSTM1, CFHR1/3, LPA, CYPs), blood / immune genes
        (APOBEC3B, RHD, ...), epidermal cornified-envelope genes (LCE3B/C), salivary amylase, testis-specific
        genes. They are tissue-restricted and little expressed in brain.
    """
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    ci = {c: i for i, c in enumerate(classes)}

    def col(name):
        return idx["log1p_tpm_" + name]

    brain = [i for f, i in idx.items() if "_brain_" in f]
    allv = np.ones(D) / D
    brainv = np.zeros(D)
    brainv[brain] = 1.0 / len(brain)

    w = np.zeros(D)
    # broad expression level
    w += 0.8 * allv
    # brain expression (neurodevelopmental HI genes)
    w += 0.7 * brainv
    # mesenchymal / vascular / nerve (connective tissue, developmental signalling genes)
    for name, a in [("cells_cultured_fibroblasts", 0.25), ("artery_aorta", 0.07), ("artery_tibial", 0.07),
                    ("nerve_tibial", 0.1), ("pituitary", 0.05), ("ovary", 0.05), ("uterus", 0.05)]:
        w[col(name)] += a

    # tissue specificity penalties: weight on tissue minus the same weight spread over all tissues
    spec = [("liver", 0.45), ("whole_blood", 0.35), ("spleen", 0.15), ("cells_ebv_transformed_lymphocytes", 0.15),
            ("testis", 0.30), ("pancreas", 0.20), ("skin_sun_exposed_lower_leg", 0.10),
            ("skin_not_sun_exposed_suprapubic", 0.10), ("esophagus_mucosa", 0.10),
            ("minor_salivary_gland", 0.08), ("kidney_cortex", 0.08), ("small_intestine_terminal_ileum", 0.06),
            ("colon_transverse", 0.06), ("lung", 0.05)]
    for name, a in spec:
        w[col(name)] -= a
        w += a * allv

    # hidden units
    rows, b1, out = [], [], []
    # 1) nearly unexpressed everywhere -> extra penalty
    rows.append(-allv); b1.append(-0.8); out.append(-1.0)
    # 2) strongly testis-specific -> extra penalty
    r = -allv.copy(); r[col("testis")] += 1.0
    rows.append(r); b1.append(-1.0); out.append(-0.6)
    # 3) strongly liver-specific -> extra penalty
    r = -allv.copy(); r[col("liver")] += 1.0
    rows.append(r); b1.append(-1.0); out.append(-0.6)
    # 4) strongly blood/immune-specific -> extra penalty
    r = -allv.copy()
    for name in ["whole_blood", "spleen", "cells_ebv_transformed_lymphocytes"]:
        r[col(name)] += 1.0 / 3
    rows.append(r); b1.append(-0.8); out.append(-0.6)
    # 5) not expressed in brain at all while expressed elsewhere -> mild penalty
    r = allv - brainv
    rows.append(r); b1.append(-0.8); out.append(-0.4)

    W1 = np.array(rows)
    b1 = np.array(b1)
    H = len(rows)

    W0 = np.zeros((2, D))
    W0[ci["haploinsufficient"]] = w / 2
    W0[ci["dosage_sensitivity_unlikely"]] = -w / 2
    W2 = np.zeros((2, H))
    W2[ci["haploinsufficient"]] = np.array(out) / 2
    W2[ci["dosage_sensitivity_unlikely"]] = -np.array(out) / 2
    # prior: ~93% positive in training -> bias positive
    b = np.zeros(2)
    b[ci["haploinsufficient"]] = 1.0
    b[ci["dosage_sensitivity_unlikely"]] = -1.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
