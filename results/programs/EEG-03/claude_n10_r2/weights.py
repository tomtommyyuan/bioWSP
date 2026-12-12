import numpy as np

# Score s = logit[right_fist] - logit[left_fist].
# Imagined movement of one hand desynchronises (lowers) mu and beta power over the
# contralateral sensorimotor cortex: right fist -> left hemisphere (C3 side) drops,
# left fist -> right hemisphere (C4 side) drops. So a negative left-minus-right
# change from the pre-cue baseline points to right_fist.
# Only baseline-referenced (erd) lateralisation features are used: absolute
# left-minus-right power differs strongly between people (skull, electrode contact)
# and carries little class information without per-person calibration.
# Each feature is clipped to +-CLIP dB (via two ReLUs) so that single trials with
# artefacts (blinks, EMG, electrode pops; nothing is removed) cannot dominate the vote.
# (feature, weight, clip in dB)
TERMS = [
    # mu (8-13 Hz): the strongest, most reliable lateralised ERD; C3/C4 is the hand area
    ("mu_C3_minus_C4_erd_db", -1.0, 4.0),
    ("mu_CP3_minus_CP4_erd_db", -0.7, 4.0),
    ("mu_FC3_minus_FC4_erd_db", -0.3, 3.5),
    # beta (13-30 Hz): also lateralised, somewhat weaker and smaller in dB range
    ("beta_C3_minus_C4_erd_db", -0.6, 2.5),
    ("beta_CP3_minus_CP4_erd_db", -0.4, 2.5),
    ("beta_FC3_minus_FC4_erd_db", -0.2, 2.5),
]


BAND_SCALE = {"mu": 1.0, "beta": 1.0 / 0.6}
CLIP_SCALE = 0.35  # tight clipping: each feature votes with nearly its sign
# Most volunteers are right-handed; their left (dominant) hemisphere tends to show
# stronger ERD whatever the side imagined, which skews C3-minus-C4 negative and the
# score toward right_fist. A small negative offset compensates.
SCORE_BIAS = -0.2


def build(features, classes):
    terms = [(n, wt * BAND_SCALE[n.split("_")[0]], c * CLIP_SCALE) for n, wt, c in TERMS]
    terms = [t for t in terms if t[1] != 0.0]
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    nf, nc = len(features), len(classes)
    H = 2 * len(terms)
    w = np.zeros(nf)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    v = np.zeros(H)  # hidden -> score
    # clip(x, -c, c) = x - relu(x - c) + relu(-x - c)
    for k, (name, wt, c) in enumerate(terms):
        i = idx[name]
        w[i] = wt
        W1[2 * k, i] = 1.0
        b1[2 * k] = -c
        v[2 * k] = -wt
        W1[2 * k + 1, i] = -1.0
        b1[2 * k + 1] = -c
        v[2 * k + 1] = wt
    r, l = cidx["right_fist"], cidx["left_fist"]
    W0 = np.zeros((nc, nf))
    W0[r], W0[l] = 0.5 * w, -0.5 * w
    W2 = np.zeros((nc, H))
    W2[r], W2[l] = 0.5 * v, -0.5 * v
    b = np.zeros(nc)
    b[r], b[l] = 0.5 * SCORE_BIAS, -0.5 * SCORE_BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
