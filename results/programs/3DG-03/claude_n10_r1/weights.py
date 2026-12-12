import numpy as np

# Hand-set weights (no fitting). Score = logit(detected) - logit(not_detected).
# Prior knowledge used:
#  * Distance dominates: raw contact frequency falls roughly as a power law of genomic distance, and even
#    though CHiCAGO models a distance-dependent background, its power (and the number of significant calls)
#    drops steeply with distance. One scaled unit of log10_distance is ~0.41 log10 units (~2.6-fold).
#  * Active, strongly acetylated enhancers (high H3K27ac signal) are the ones most often found looped to
#    promoters; H3K4me1 signal adds a little.
#  * Active promoters (H3K27ac on the bait) are hubs with many detected contacts; H3K4me1 at a promoter
#    fragment marks an active/poised regulatory neighbourhood.
LINEAR = {
    'log10_distance': -1.3,
    'other_end_enhancer_fraction': 0.15,
    'other_end_h3k4me1_fraction': 0.15,
    'other_end_h3k27ac_fraction': 0.15,
    'other_end_h3k4me1_signal': 0.15,
    'other_end_h3k27ac_signal': 0.35,
    'bait_h3k4me1_fraction': 0.0,
    'bait_h3k27ac_fraction': 0.0,
    'bait_h3k4me1_signal': 0.05,
    'bait_h3k27ac_signal': 0.15,
    'bait_h3k4me1_present': 0.2,
    'bait_h3k27ac_present': 0.4,
}
BIAS = -3.5

# Hidden unit: CHiCAGO's distance-dependent ("Brownian") background is very high at short range, so its power
# to call a contact significant drops again close to the bait.  relu(-d - 2) is active below scaled -2
# (~45 kb); its output weight -2.0 outweighs the linear slope (-1.3), so the score peaks around 45 kb and
# falls on both sides.
HIDDEN = [
    # (weights dict, bias, output weight on score)
    ({'log10_distance': -1.0}, -2.0, -2.0),   # active below scaled -2 (~ <45 kb)
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index('detected')
    neg = classes.index('not_detected')
    nf = len(features)
    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b[pos] = BIAS
    H = len(HIDDEN)
    out = {'W0': W0, 'b': b}
    if H:
        W1 = np.zeros((H, nf))
        b1 = np.zeros(H)
        W2 = np.zeros((2, H))
        for h, (ws, bb, ow) in enumerate(HIDDEN):
            for f, w in ws.items():
                W1[h, idx[f]] = w
            b1[h] = bb
            W2[pos, h] = ow
        out.update(W1=W1, b1=b1, W2=W2)
    _ = neg
    return out
