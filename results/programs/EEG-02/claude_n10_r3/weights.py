import numpy as np

QUANTS = ['line_length', 'rms', 'delta', 'theta', 'alpha', 'beta', 'gamma']

# Broadband rise over the file background, averaged over channels.
MEAN_W = {'line_length': 0.2, 'rms': 0.2, 'delta': 0.2, 'theta': 0.2,
          'alpha': 0.2, 'beta': 0.2, 'gamma': 0.1}
# Spatial spread: a rise confined to one channel (max far above mean) is an electrode
# artefact more often than a seizure -> penalise (max_rel - mean_rel).
FOCAL_PEN = 0.1

LINEAR_EXTRA = {
    'entropy_mean': -4.0,
}

HIDDEN = [
    # dropouts / flat recording
    ({'line_length_mean_rel_db': -1.0}, -10.0, -2.0),
    # no recording at all: entropy ~0, guard against the entropy reward
    ({'entropy_mean': -20.0}, 4.0, -10.0),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    k = {c: i for i, c in enumerate(classes)}['ictal']
    n = len(features)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for q in QUANTS:
        W0[k, idx[q + '_mean_rel_db']] += MEAN_W[q] + FOCAL_PEN
        W0[k, idx[q + '_max_rel_db']] -= FOCAL_PEN
    for f, w in LINEAR_EXTRA.items():
        W0[k, idx[f]] += w
    b[k] = 4.0 * 0.70
    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (ws, bias, out) in enumerate(HIDDEN):
        for f, w in ws.items():
            W1[j, idx[f]] += w
        b1[j] = bias
        W2[k, j] = out
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
