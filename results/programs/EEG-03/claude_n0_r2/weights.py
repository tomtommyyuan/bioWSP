import numpy as np

# Imagined movement of one hand desynchronises (ERD) the mu and beta rhythms over the
# contralateral sensorimotor cortex more than over the ipsilateral one.
#   left fist  -> stronger ERD at C4 (right hemisphere) -> (C3 - C4) ERD tends to be > 0
#   right fist -> stronger ERD at C3 (left hemisphere)  -> (C3 - C4) ERD tends to be < 0
# So the evidence for right_fist is  -sum_k w_k * clip(lateralisation_k).
# Only baseline-referenced (ERD) lateralisations are used: absolute power differences
# between hemispheres are dominated by per-person offsets (skull, electrode contact) and
# the model has to work on unseen people without calibration.
# Each term is clipped by a pair of ReLU units so that an artefactual trial cannot let one
# feature dominate the vote.

# (feature, weight, clip in dB)
TERMS = [
    ("mu_C3_minus_C4_erd_db", 1.00, 6.0),
    ("beta_C3_minus_C4_erd_db", 0.80, 4.0),
    ("mu_CP3_minus_CP4_erd_db", 0.60, 6.0),
    ("beta_CP3_minus_CP4_erd_db", 0.45, 4.0),
    ("mu_FC3_minus_FC4_erd_db", 0.30, 5.0),
    ("beta_FC3_minus_FC4_erd_db", 0.20, 3.5),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    L, R = ci["left_fist"], ci["right_fist"]
    n = len(features)
    H = 2 * len(TERMS)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))

    # clip(z, -a, a) = relu(z + a) - relu(z - a) - a
    for k, (name, w, a) in enumerate(TERMS):
        j = idx[name]
        u, v = 2 * k, 2 * k + 1
        W1[u, j] = 1.0
        b1[u] = a
        W1[v, j] = 1.0
        b1[v] = -a
        # score s = w * clip(z); logit_left = +s/2, logit_right = -s/2
        W2[L, u] += 0.5 * w
        W2[L, v] -= 0.5 * w
        W2[R, u] -= 0.5 * w
        W2[R, v] += 0.5 * w
        b[L] -= 0.5 * w * a
        b[R] += 0.5 * w * a

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
