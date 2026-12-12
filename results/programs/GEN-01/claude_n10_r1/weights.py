import numpy as np

# Hand-set model: haploinsufficient (HI) genes tend to be broadly and robustly expressed
# (transcription factors, chromatin regulators, signalling, structural genes), often with
# extra weight in brain (neurodevelopmental disorders) and in fibroblasts / connective
# tissue (collagens, fibrillins).  Genes whose dosage sensitivity is unlikely tend to be
# tissue-restricted (testis, liver, pancreas, blood/immune) or barely expressed anywhere.

# Tunable constants (set by hand)
A_MEAN = 1.0        # overall expression level across all tissues
A_BRAIN = 1.0      # brain enrichment relative to the overall mean
A_FIB = 0.3         # fibroblast / connective-tissue enrichment
A_TESTIS = -0.5     # testis-specific expression
A_LIVER = -0.5      # liver-specific expression
A_BLOOD = -0.4      # blood / immune-specific expression
A_PANC = -0.4       # pancreas-specific expression
A_LOW = -1.5       # breadth penalty: tissues where the gene is nearly absent
LOW_THR = 0.8       # below -LOW_THR (standardized) counts as "nearly absent"
A_SAT = -0.5        # dampen extremely high overall expression
SAT_THR = 1.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)

    def v(names):
        w = np.zeros(n)
        for nm in names:
            w[idx[nm]] = 1.0
        return w / len(names)

    all_mean = np.ones(n) / n
    brain = v([f for f in features if "_brain_" in f])
    fib = v(["log1p_tpm_cells_cultured_fibroblasts", "log1p_tpm_artery_aorta",
             "log1p_tpm_artery_tibial", "log1p_tpm_adipose_subcutaneous"])
    testis = v(["log1p_tpm_testis"])
    liver = v(["log1p_tpm_liver"])
    blood = v(["log1p_tpm_whole_blood", "log1p_tpm_spleen",
               "log1p_tpm_cells_ebv_transformed_lymphocytes"])
    panc = v(["log1p_tpm_pancreas"])

    lin = (A_MEAN * all_mean
           + A_BRAIN * (brain - all_mean)
           + A_FIB * (fib - all_mean)
           + A_TESTIS * (testis - all_mean)
           + A_LIVER * (liver - all_mean)
           + A_BLOOD * (blood - all_mean)
           + A_PANC * (panc - all_mean))

    # Hidden layer: one unit per tissue detecting near-absence, plus a saturation unit.
    H = n + 1
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    s = np.zeros(H)
    for t in range(n):
        W1[t, t] = -1.0
        b1[t] = -LOW_THR
        s[t] = A_LOW / n * 3.0
    W1[n] = all_mean
    b1[n] = -SAT_THR
    s[n] = A_SAT

    W0 = np.zeros((2, n))
    W0[1] = lin / 2
    W0[0] = -lin / 2
    W2 = np.zeros((2, H))
    W2[1] = s / 2
    W2[0] = -s / 2
    b = np.array([-0.5, 0.5])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
