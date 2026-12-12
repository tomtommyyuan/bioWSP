import numpy as np

# Hand-set weights for scoring promoter-capture Hi-C (CHiCAGO >= 5) detection of
# promoter / putative-enhancer pairs in monocytes.  No fitting: every constant below
# is a prior from chromatin biology and from how CHiCAGO's power depends on read depth.
#
# Scale note: log10_distance has ~0.37 log10 units per standard deviation
# (20 kb -> about -3, 1 Mb -> about +1.2, median ~460 kb -> +0.27).

# Linear contributions to the "detected" logit (logit of not_detected is kept at 0).
LINEAR = {
    # Genomic distance: contact frequency falls roughly as a power law, so read counts,
    # and therefore CHiCAGO's power to call a pair, fall steeply with distance.
    'log10_distance': -0.60,
    # Candidate-enhancer activity: stronger H3K27ac marks the most active enhancers, which
    # are the ones most often found looping to promoters; H3K4me1 adds a little.
    'other_end_h3k27ac_signal': 0.35,
    'other_end_h3k4me1_signal': 0.15,
    # Coverage fractions: broad acetylated domains (super-enhancer-like) favour contact,
    # but high coverage also means a short fragment (fewer reads), so keep these small.
    'other_end_enhancer_fraction': 0.08,
    'other_end_h3k27ac_fraction': 0.08,
    'other_end_h3k4me1_fraction': 0.00,
    # Promoter activity: active (acetylated) promoters engage more enhancers and
    # show more detectable interactions than poised / inactive promoters.
    'bait_h3k27ac_present': 0.45,
    'bait_h3k27ac_signal': 0.15,
    'bait_h3k27ac_fraction': 0.08,
    'bait_h3k4me1_present': 0.20,
    'bait_h3k4me1_signal': 0.05,
    'bait_h3k4me1_fraction': 0.05,
}

# Baseline: ~4% detected -> logit about -3.2, minus the average contribution of the flags.
BIAS = -3.6


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos, neg = cidx['detected'], cidx['not_detected']
    n = len(features)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[pos, idx[name]] = w
    b[pos] = BIAS

    # Hidden units (piecewise-linear shape corrections).
    H = 3
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    d = idx['log10_distance']

    # h0: extra steepness at short range (< ~150 kb, scaled < -1): read counts rise fastest
    # there, so detection is much more likely for the closest pairs.
    W1[0, d] = -1.0
    b1[0] = -1.0
    W2[pos, 0] = 0.40

    # h1: flatten the decline at the far end (> ~700 kb): pairs with no reads were
    # removed from the set, and there the remaining calls are a weak, flat tail.
    W1[1, d] = 1.0
    b1[1] = -0.6
    W2[pos, 1] = 0.25

    # h2: a strongly acetylated enhancer close to the promoter is the archetypal loop;
    # small bonus for enhancer H3K27ac signal combined with short distance.
    W1[2, idx['other_end_h3k27ac_signal']] = 0.5
    W1[2, d] = -0.5
    b1[2] = 0.0
    W2[pos, 2] = 0.15

    W2[neg] = 0.0
    W0[neg] = 0.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
