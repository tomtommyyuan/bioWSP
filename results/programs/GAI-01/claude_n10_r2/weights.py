import numpy as np

# Hand-set model, no training.  score = logits[1] - logits[0]  (positive -> parkinsons).
#
#   score = BIAS + sum_k w_k * clip(x_k, LO, HI) + W_LOAD * |left_load - right_load|
#
# Prior knowledge of parkinsonian gait (Hausdorff et al. insole studies, PD gait literature):
#  - stride-time variability (CV) is markedly elevated in PD        -> strongest positive cue
#  - double support / stance fraction is prolonged                  -> positive
#  - stride time slightly longer / hesitant (freezing episodes)     -> weak positive
#  - heel-strike and push-off peaks are blunted, the force curve is
#    flatter (lower normalized p95 and lower normalized IQR)        -> negative
#  - left-right asymmetry (PD is typically asymmetric in onset)     -> positive
#  - per-foot normalized mean load: no directional prior on its own,
#    but a left/right imbalance of load is an asymmetry cue         -> positive on |L-R|
WEIGHTS = {
    'stride_cv': 0.8,
    'stance_fraction': 0.4,
    'stride_mean_s': 0.2,
    'normalized_force_p95': -0.5,
    'normalized_force_iqr': -0.35,
    'normalized_mean_load': 0.0,
}
ASYM = {
    'stride_time_asymmetry': 0.35,
    'stance_fraction_asymmetry': 0.35,
}
W_LOAD = 0.15
# Saturation range for every standardized input: heavy-tailed outliers (artefactual
# strides, extreme asymmetry) should not dominate the ranking.
LO, HI = -2.0, 2.0
# Medians of the positive cues sit below 0 (right-skewed features); training prevalence is 58% PD.
BIAS = 0.6


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    n = len(features)

    w = np.zeros(n)
    for side in ('left_', 'right_'):
        for name, v in WEIGHTS.items():
            w[idx[side + name]] = v
    for name, v in ASYM.items():
        w[idx[name]] = v

    # Hidden units 0..n-1: relu(x - LO); n..2n-1: relu(x - HI).
    # clip(x) = LO + relu(x - LO) - relu(x - HI).
    # Hidden units 2n, 2n+1: relu(L - R), relu(R - L)  -> |L - R| of the mean load.
    H = 2 * n + 2
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W1[:n] = np.eye(n)
    b1[:n] = -LO
    W1[n:2 * n] = np.eye(n)
    b1[n:2 * n] = -HI
    L, R = idx['left_normalized_mean_load'], idx['right_normalized_mean_load']
    W1[2 * n, L], W1[2 * n, R] = 1.0, -1.0
    W1[2 * n + 1, L], W1[2 * n + 1, R] = -1.0, 1.0

    s = np.zeros(H)          # score contribution of each hidden unit
    s[:n] = w
    s[n:2 * n] = -w
    s[2 * n:] = W_LOAD
    bias = BIAS + LO * w.sum()

    W2 = np.zeros((2, H))
    W2[ci['parkinsons']] = s / 2
    W2[ci['control']] = -s / 2
    b = np.zeros(2)
    b[ci['parkinsons']] = bias / 2
    b[ci['control']] = -bias / 2
    W0 = np.zeros((2, n))
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
