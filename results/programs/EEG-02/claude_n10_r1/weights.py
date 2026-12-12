import numpy as np

# Hand-set seizure detector. score = logits[1] - logits[0].
# All weights are put on the "ictal" logit; the "non_ictal" logit is zero.

LINEAR = {
    'line_length_mean_rel_db': 1.0,
    'rms_mean_rel_db': 1.0,
    'line_length_max_rel_db': 0.3,
    'theta_mean_rel_db': 0.3,
    'entropy_mean': -5.0,
}
BIAS = -6.0 + 5.0 * 0.7

HINGES = [
    # Line length rises much more than amplitude: fast / muscle activity only.
    (-1.0, {'line_length_mean_rel_db': 1.0, 'rms_mean_rel_db': -1.0}, -2.0),
    # Amplitude rises much more than line length: slow waves / movement only.
    (-1.0, {'line_length_mean_rel_db': -1.0, 'rms_mean_rel_db': 1.0}, -2.0),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    n = len(features)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[ci['ictal'], idx[f]] = w
    b[ci['ictal']] = BIAS

    H = len(HINGES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (w2, coefs, bias) in enumerate(HINGES):
        for f, c in coefs.items():
            W1[h, idx[f]] = c
        b1[h] = bias
        W2[ci['ictal'], h] = w2
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
