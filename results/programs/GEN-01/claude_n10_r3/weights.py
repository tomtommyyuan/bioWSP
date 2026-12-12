import numpy as np

# Hand-set linear model on adult tissue expression.
# Ideas (no fitting):
#  * Haploinsufficient genes are mostly developmental regulators, chromatin / transcription
#    machinery, synaptic and structural genes: broadly expressed and, above all, expressed in brain.
#  * Genes where healthy people carry loss-of-function variants tend to be tissue-restricted
#    (testis, blood/immune, liver metabolism, pancreas secretion) or barely expressed anywhere.
# So: score = a * mean(all tissues) + c * mean(brain)
#             - penalties for expression concentrated in testis / blood / liver / pancreas
#               relative to the gene's own average level.

CFG = dict(
    a_all=2.0,     # overall expression level / breadth
    c_brain=1.0,   # brain expression
    c_fibro=0.2,    # cultured fibroblasts (connective tissue / ECM genes)
    p_testis=0.5,   # testis-specific spike
    p_blood=0.4,    # whole blood / EBV lymphocytes / spleen (immune)
    p_liver=0.3,
    p_pancreas=0.2,
    p_spike=0.3,    # penalty per non-brain tissue with a strong expression spike
    spike_thr=1.0,  # spike = tissue value above the gene's mean by more than this (SD units)
)


def build(features, classes, cfg=None):
    cfg = dict(CFG, **(cfg or {}))
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)

    allv = np.ones(n) / n
    brain = np.array([1.0 if '_brain_' in f else 0.0 for f in features])
    brain /= brain.sum()

    def one(name):
        v = np.zeros(n)
        v[idx[name]] = 1.0
        return v

    w += cfg['a_all'] * allv
    w += cfg['c_brain'] * brain
    w += cfg['c_fibro'] * (one('log1p_tpm_cells_cultured_fibroblasts') - allv)
    w -= cfg['p_testis'] * (one('log1p_tpm_testis') - allv)
    blood = (one('log1p_tpm_whole_blood') + one('log1p_tpm_cells_ebv_transformed_lymphocytes')
             + one('log1p_tpm_spleen')) / 3.0
    w -= cfg['p_blood'] * (blood - allv)
    w -= cfg['p_liver'] * (one('log1p_tpm_liver') - allv)
    w -= cfg['p_pancreas'] * (one('log1p_tpm_pancreas') - allv)

    pos = classes.index('haploinsufficient')
    W0 = np.zeros((2, n))
    W0[pos] = w / 2.0
    W0[1 - pos] = -w / 2.0
    b = np.zeros(2)
    b[pos] = 1.0
    b[1 - pos] = -1.0
    out = {'W0': W0, 'b': b}

    # Hidden layer: one unit per non-brain tissue that fires when the gene is far more
    # expressed there than its own average (a tissue-restricted spike); each spike is penalized.
    if cfg['p_spike'] > 0:
        tis = [i for i, f in enumerate(features) if '_brain_' not in f]
        H = len(tis)
        W1 = np.zeros((H, n))
        for h, t in enumerate(tis):
            W1[h] = -allv
            W1[h, t] += 1.0
        b1 = -cfg['spike_thr'] * np.ones(H)
        W2 = np.zeros((2, H))
        W2[pos] = -cfg['p_spike'] / 2.0
        W2[1 - pos] = cfg['p_spike'] / 2.0
        out.update(W1=W1, b1=b1, W2=W2)
    return out
