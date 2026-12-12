import numpy as np

# Imagined movement of one hand desynchronises (lowers) mu and beta power over the
# contralateral sensorimotor cortex (C3 for the right hand, C4 for the left hand).
# Right-fist imagery -> ERD at C3 stronger than at C4 -> (C3 - C4) ERD difference negative.
# Left-fist imagery  -> ERD at C4 stronger -> (C3 - C4) ERD difference positive.
# We use the ERD (imagery minus pre-cue rest) hemispheric differences, which remove each
# person's fixed left/right power asymmetry (the raw *_minus_*_db features carry large
# person-specific offsets and are not used). Each term is clipped to limit artefacts.

# (feature, weight, clip level in dB)
TERMS = [
    ("mu_C3_minus_C4_erd_db", 1.0, 6.0),
    ("mu_CP3_minus_CP4_erd_db", 0.6, 6.0),
    ("mu_FC3_minus_FC4_erd_db", 0.3, 6.0),
    ("beta_C3_minus_C4_erd_db", 0.6, 4.0),
    ("beta_CP3_minus_CP4_erd_db", 0.4, 4.0),
    ("beta_FC3_minus_FC4_erd_db", 0.2, 4.0),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    R, L = ci["right_fist"], ci["left_fist"]
    n = len(features)
    H = 2 * len(TERMS)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))

    # right-fist score s = -sum_k w_k * clip(z_k, -c, c)
    # clip(z) = z - relu(z - c) + relu(-z - c)
    for k, (name, w, c) in enumerate(TERMS):
        j = idx[name]
        sw = -w  # sign: negative C3-C4 ERD difference => right fist
        W0[R, j] += sw / 2
        W0[L, j] -= sw / 2
        # relu(z - c)
        W1[2 * k, j] = 1.0
        b1[2 * k] = -c
        W2[R, 2 * k] = -sw / 2
        W2[L, 2 * k] = sw / 2
        # relu(-z - c)
        W1[2 * k + 1, j] = -1.0
        b1[2 * k + 1] = -c
        W2[R, 2 * k + 1] = sw / 2
        W2[L, 2 * k + 1] = -sw / 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
