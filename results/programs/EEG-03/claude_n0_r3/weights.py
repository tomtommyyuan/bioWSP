import numpy as np

# Imagined movement of one hand desynchronises (weakens) the mu and beta rhythms over the
# sensorimotor cortex of the opposite hemisphere: right fist -> ERD at C3/CP3/FC3,
# left fist -> ERD at C4/CP4/FC4.  The feature "<band>_<L>_minus_<R>_erd_db" is
# (change at left site) - (change at right site); it is negative for right-fist imagery
# and positive for left-fist imagery.  It is baselined within the trial, so it is robust to
# the large between-person differences in absolute power that make the raw *_db features
# useless without calibration.
#
# Each lateralisation feature is clipped to +-c dB with two ReLU units
# (clip(x) = relu(x + c) - relu(x - c) - c) so that a single artefact-laden pair cannot
# dominate the vote.  The clipped values are summed with weights favouring the hand-knob
# sites C3/C4 and the mu band, where the contralateral ERD is strongest.

# (feature, weight, clip in dB)
TERMS = [
    ("mu_C3_minus_C4_erd_db", 1.00, 4.0),
    ("mu_CP3_minus_CP4_erd_db", 0.70, 4.0),
    ("mu_FC3_minus_FC4_erd_db", 0.35, 4.0),
    ("beta_C3_minus_C4_erd_db", 0.60, 3.0),
    ("beta_CP3_minus_CP4_erd_db", 0.40, 3.0),
    ("beta_FC3_minus_FC4_erd_db", 0.25, 3.0),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    L, R = cidx["left_fist"], cidx["right_fist"]
    n = len(features)
    H = 2 * len(TERMS)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))

    for k, (name, w, c) in enumerate(TERMS):
        j = idx[name]
        # unit 2k: relu(x + c); unit 2k+1: relu(x - c)
        W1[2 * k, j] = 1.0
        b1[2 * k] = c
        W1[2 * k + 1, j] = 1.0
        b1[2 * k + 1] = -c
        # clipped value s = relu(x+c) - relu(x-c) - c ; left_fist evidence is +s
        W2[L, 2 * k] += 0.5 * w
        W2[L, 2 * k + 1] -= 0.5 * w
        W2[R, 2 * k] -= 0.5 * w
        W2[R, 2 * k + 1] += 0.5 * w
        b[L] -= 0.5 * w * c
        b[R] += 0.5 * w * c

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
