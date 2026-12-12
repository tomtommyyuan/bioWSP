import numpy as np

# Hand-set coefficients (scaled-input units) for the log-odds of a CHiCAGO-detected contact.
COEF = {
    # Contact frequency falls roughly as a power of genomic distance; one scaled unit is
    # ~0.37 log10 units (~2.3x distance).
    'log10_distance': -1.30,
    # Enhancer activity: H3K27ac strength marks active enhancers, which loop more to promoters.
    'other_end_h3k27ac_signal': 0.35,
    'other_end_h3k4me1_signal': 0.15,
    # Coverage fractions: broader marked domains = stronger, larger enhancer elements
    # (checked on dev: a negative "short fragment" reading of these was clearly worse).
    'other_end_enhancer_fraction': 0.20,
    'other_end_h3k4me1_fraction': 0.10,
    'other_end_h3k27ac_fraction': 0.10,
    # Promoter activity: active promoters (H3K27ac) are hubs with many detected contacts.
    'bait_h3k27ac_present': 0.50,
    'bait_h3k27ac_signal': 0.20,
    'bait_h3k4me1_present': 0.20,
    'bait_h3k4me1_signal': 0.05,
    'bait_h3k4me1_fraction': 0.10,
    'bait_h3k27ac_fraction': 0.10,
}
BIAS = -3.3

# Optional hinge units: list of (feature, threshold, slope) adding slope*relu(x - threshold).
HINGES = [
    # Below ~90 kb (scaled -1.5) the slope reverses mildly (-1.3 + 1.8 = +0.5 per unit):
    # CHiCAGO's distance-dependent background is very high at short range, so a real
    # contact there needs a large read excess to reach score 5.
    # The leading '-' means relu(-x - 1.5); handled in build().
    ('-log10_distance', 1.5, -1.8),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)
    for f, c in COEF.items():
        w[idx[f]] = c
    W0 = np.zeros((2, n))
    W0[1] = w
    b = np.array([0.0, BIAS])
    out = {'W0': W0, 'b': b}
    if HINGES:
        H = len(HINGES)
        W1 = np.zeros((H, n))
        b1 = np.zeros(H)
        W2 = np.zeros((2, H))
        for h, (f, t, s) in enumerate(HINGES):
            if f.startswith('-'):
                W1[h, idx[f[1:]]] = -1.0
            else:
                W1[h, idx[f]] = 1.0
            b1[h] = -t
            W2[1, h] = s
        out.update(W1=W1, b1=b1, W2=W2)
    return out
