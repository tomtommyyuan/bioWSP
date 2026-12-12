import numpy as np


def build(features, classes):
    """Hand-set model: score = evidence that a lethal knockout dies before E9.5.

    Early (pre-E9.5) lethality is dominated by cell-autonomously essential
    housekeeping genes (ribosome, spliceosome, replication, proteasome, RNA pol),
    which are depleted in CRISPR screens of cultured cells, are broadly and highly
    expressed in proliferating cells, have short transcripts and few paralogs.
    Later lethality is dominated by developmental/tissue-specific regulators
    (signalling, transcription factors, cardiovascular/placental/neural genes):
    non-essential in culture, longer transcripts, more paralogs, more
    tissue-restricted (e.g. brain-biased) adult expression.
    """
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    early, late = ci["before_e9_5"], ci["later_window"]
    d = len(features)

    w = np.zeros(d)
    w[idx["avana_crispr_mean"]] = -1.0                 # more negative = essential = early
    w[idx["log1p_tpm_transformed_fibroblasts"]] = 0.35  # proliferating-cell housekeeping
    w[idx["log1p_tpm_testis"]] = 0.15                   # cell-cycle/meiotic-proliferative tissue
    w[idx["log1p_tpm_ovary"]] = 0.05
    w[idx["log1p_tpm_brain_cortex"]] = -0.25            # neural/tissue-specific bias -> later
    w[idx["log1p_paralogues_30aa"]] = -0.35             # redundancy -> later/milder
    w[idx["log1p_transcript_length_max"]] = -0.2        # long developmental regulators -> later
    # masks: missing expression often = poorly annotated / non-housekeeping; tiny effect
    w[idx["measured_adult_tpm_panel"]] = 0.0
    w[idx["measured_transcript_length"]] = 0.0

    W0 = np.zeros((2, d))
    W0[early] = w / 2.0
    W0[late] = -w / 2.0
    b = np.zeros(2)

    # Hidden layer: extra push for the strongly essential tail of the CRISPR score
    # (core-essential genes almost always die peri-implantation).
    H = 1
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W1[0, idx["avana_crispr_mean"]] = -1.0
    b1[0] = -0.8          # active when z_avana < -0.8 (about the top ~15% most essential)
    W2 = np.zeros((2, H))
    W2[early, 0] = 0.5
    W2[late, 0] = -0.5

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
