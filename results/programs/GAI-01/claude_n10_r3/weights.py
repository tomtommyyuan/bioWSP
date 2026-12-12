import numpy as np

# Hand-set linear model: score = sum_i w_i * x_i (standardized inputs).
# Signs come from known parkinsonian gait changes:
#  - higher stride-time variability (CV)              -> PD
#  - longer stance / double support                   -> PD
#  - slightly longer, slower strides                  -> PD
#  - reduced peak force (weaker heel strike/push-off) -> PD
#  - flatter force profile (smaller IQR)              -> PD
#  - larger left-right asymmetry                      -> PD (mild weight)
WEIGHTS = {
    "stride_mean_s": 0.3,
    "stride_cv": 0.8,
    "stance_fraction": 0.5,
    "normalized_mean_load": 0.0,
    "normalized_force_p95": -0.5,
    "normalized_force_iqr": -0.3,
}
ASYM = {
    "stride_time_asymmetry": 0.3,
    "stance_fraction_asymmetry": 0.3,
}
BIAS = 0.3  # training prevalence 58/99 PD


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for side in ("left_", "right_"):
        for k, v in WEIGHTS.items():
            if side + k in idx:
                w[idx[side + k]] = v
    for k, v in ASYM.items():
        if k in idx:
            w[idx[k]] = v
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    W0[ci["parkinsons"]] = w / 2
    W0[ci["control"]] = -w / 2
    b[ci["parkinsons"]] = BIAS / 2
    b[ci["control"]] = -BIAS / 2
    return {"W0": W0, "b": b}
