import numpy as np

# Hand-set weights (no fitting). Positive weight = pushes toward "parkinsons".
# Rationale (literature on parkinsonian gait, e.g. Hausdorff et al., Plotnik et al.):
#  - stride-time variability (CV) is the most robust marker: markedly higher in PD.
#  - stance fraction / double support is prolonged in PD (shorter swing phase).
#  - mean stride time is similar or slightly longer in PD at usual pace -> small weight.
#  - the vertical GRF is flattened in PD (weaker heel strike and push-off):
#    lower normalized peak (p95) and smaller force swing (IQR).
#  - left-right asymmetry of stride time and stance is larger in PD.
#  - normalized mean load: no clear directional expectation -> 0.
WEIGHTS = {
    "stride_mean_s": 0.20,
    "stride_cv": 0.80,
    "stance_fraction": 0.45,
    "normalized_mean_load": 0.0,
    "normalized_force_p95": -0.30,
    "normalized_force_iqr": -0.20,
    "stride_time_asymmetry": 0.35,
    "stance_fraction_asymmetry": 0.30,
}

# Inputs are heavy-tailed (99th pct up to ~+4 SD). Cap each input's contribution
# above CAP SD with a ReLU (x - relu(x - CAP)), so one artefactual outlier does not
# dominate the score.
CAP = 2.5


def _base(name):
    for side in ("left_", "right_"):
        if name.startswith(side):
            return name[len(side):]
    return name


def build(features, classes):
    n = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    pd_i, co_i = ci["parkinsons"], ci["control"]

    w = np.array([WEIGHTS.get(_base(f), 0.0) for f in features], dtype=float)

    W0 = np.zeros((2, n))
    W0[pd_i] = w / 2.0
    W0[co_i] = -w / 2.0
    b = np.zeros(2)
    # prior: 58 PD / 41 controls -> log-odds ~ +0.35; median inputs sit slightly
    # below 0 on positively-weighted skewed features, so add a little more.
    b[pd_i] = 0.40
    b[co_i] = -0.40

    # Hidden layer: one unit per feature with nonzero weight that fires above CAP.
    used = [i for i in range(n) if w[i] > 0]   # caps only matter for upper tails of positive-weight inputs
    H = len(used)
    W1 = np.zeros((H, n))
    b1 = np.full(H, -CAP)
    W2 = np.zeros((2, H))
    for h, i in enumerate(used):
        W1[h, i] = 1.0
        W2[pd_i, h] = -w[i] / 2.0
        W2[co_i, h] = w[i] / 2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
