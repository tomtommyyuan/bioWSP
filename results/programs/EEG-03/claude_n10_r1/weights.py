import numpy as np

# Physiology: imagining a hand movement desynchronises (weakens) the mu and beta
# rhythms over the contralateral sensorimotor cortex. Right-fist imagery -> stronger
# ERD at C3 (left hemisphere) than at C4, so the left-minus-right ERD becomes
# negative; left-fist imagery -> the reverse.  The ERD (change from the pre-cue
# rest) removes most of each person's fixed hemispheric power offset, so the model
# relies mainly on the lateralised ERD features.
#
# The ERD subtracts a short (2 s) noisy baseline.  The best estimate of the
# imagery-related lateralisation is imagery_diff - alpha * baseline_diff with
# alpha a little below 1 (subject offsets are large but the baseline is noisy):
#   = alpha * erd_diff + (1 - alpha) * imagery_diff
# so the raw imagery lateralisation gets a small weight ABS_FRAC relative to ERD.
#
# score(right) = -sum_k w_k * (left - right)_k ;  logits = [-score/2, +score/2]

PAIR_WEIGHTS = {
    "mu_C3_minus_C4": 1.0,
    "mu_CP3_minus_CP4": 0.7,
    "mu_FC3_minus_FC4": 0.4,
    "beta_C3_minus_C4": 0.7,
    "beta_CP3_minus_CP4": 0.5,
    "beta_FC3_minus_FC4": 0.3,
}
ABS_FRAC = 0.15

SCALE = 0.25
BIAS = 0.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    s = np.zeros(len(features))
    for name, w in PAIR_WEIGHTS.items():
        s[idx[name + "_erd_db"]] = -w * SCALE
        s[idx[name + "_db"]] = -w * SCALE * ABS_FRAC
    W0 = np.zeros((2, len(features)))
    W0[ci["right_fist"]] = 0.5 * s
    W0[ci["left_fist"]] = -0.5 * s
    b = np.zeros(2)
    b[ci["right_fist"]] = 0.5 * BIAS
    b[ci["left_fist"]] = -0.5 * BIAS
    return {"W0": W0, "b": b}
