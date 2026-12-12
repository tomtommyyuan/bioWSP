import numpy as np

# Hand-set model: haploinsufficient (HI) genes are mostly broadly expressed regulators
# (transcription factors, chromatin modifiers, signalling and neurodevelopmental genes),
# expressed in most tissues and often enriched in brain. Genes where loss-of-function
# carriers are healthy tend to be tissue-restricted: testis-specific, immune/blood-specific,
# liver/pancreas metabolic enzymes, or barely expressed in most adult tissues.

BRAIN = "brain_"
TESTIS = ["testis"]
IMMUNE = ["whole_blood", "spleen", "cells_ebv_transformed_lymphocytes"]
GLAND = ["liver", "pancreas", "minor_salivary_gland", "stomach"]

W_MEAN = 0.8      # overall expression level / breadth
W_BRAIN = 1.0    # brain enrichment relative to the gene's own mean
W_TESTIS = -0.5   # testis enrichment
W_IMMUNE = -0.3   # immune enrichment
W_GLAND = -0.25   # digestive/metabolic gland enrichment
W_LOW = -0.6    # per tissue where the gene is near-absent (z < -1)
LOW_THR = -1.0
BIAS = 2.5
PEAK_TISSUES = ["testis", "liver", "whole_blood", "spleen", "cells_ebv_transformed_lymphocytes",
                "pancreas", "muscle_skeletal", "stomach", "skin_sun_exposed_lower_leg",
                "esophagus_mucosa"]
W_PEAK = -0.5     # per unit of excess above the gene's own mean (beyond PEAK_THR)
PEAK_THR = 1.0


def build(features, classes):
    n = len(features)
    idx = {f: i for i, f in enumerate(features)}
    names = [f.replace("log1p_tpm_", "") for f in features]

    mean = np.full(n, 1.0 / n)

    def group_mean(sel):
        v = np.zeros(n)
        ids = [i for i, s in enumerate(names) if sel(s)]
        v[ids] = 1.0 / len(ids)
        return v

    brain = group_mean(lambda s: s.startswith(BRAIN))
    testis = group_mean(lambda s: s in TESTIS)
    immune = group_mean(lambda s: s in IMMUNE)
    gland = group_mean(lambda s: s in GLAND)

    w = (W_MEAN * mean
         + W_BRAIN * (brain - mean)
         + W_TESTIS * (testis - mean)
         + W_IMMUNE * (immune - mean)
         + W_GLAND * (gland - mean))

    W0 = np.zeros((2, n))
    W0[1] = w / 2
    W0[0] = -w / 2
    b = np.array([-BIAS / 2, BIAS / 2])

    # hidden layer: one unit per tissue, fires when the gene is near-absent there
    W1_low = -np.eye(n)
    b1_low = np.full(n, LOW_THR)  # relu(LOW_THR - x) > 0 when x < LOW_THR
    w2_low = np.full(n, W_LOW)

    # peak units: fire when a gene is much higher in one tolerant-type tissue than its own mean
    peak_ids = [i for i, s in enumerate(names) if s in PEAK_TISSUES]
    W1_peak = np.zeros((len(peak_ids), n))
    for r, i in enumerate(peak_ids):
        W1_peak[r] = -mean
        W1_peak[r, i] += 1.0
    b1_peak = np.full(len(peak_ids), -PEAK_THR)
    w2_peak = np.full(len(peak_ids), W_PEAK)

    W1 = np.vstack([W1_low, W1_peak])
    b1 = np.concatenate([b1_low, b1_peak])
    w2 = np.concatenate([w2_low, w2_peak])
    W2 = np.vstack([-w2 / 2, w2 / 2])

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
