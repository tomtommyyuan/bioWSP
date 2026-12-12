import numpy as np

# Hand-set linear score: positive direction = parkinsonian gait.
# Rationale (literature on PD gait, e.g. Hausdorff et al. gait-in-PD studies):
#  - stance fraction / double support is longer in PD (shuffling, cautious gait)
#  - stride-time variability (CV) is raised in PD
#  - stride time tends to be somewhat longer (slower cadence) in PD at usual pace
#  - left/right asymmetry is raised in PD (often unilateral onset)
#  - the vertical force profile is flatter in PD (weaker heel strike and push-off),
#    so the normalized upper-percentile force and its spread are lower (weak cue)
# Left and right copies of a feature are strongly correlated, so each gets half weight.
WEIGHTS = {
    "left_stance_fraction": 0.6,
    "right_stance_fraction": 0.6,
    "left_stride_cv": 0.55,
    "right_stride_cv": 0.55,
    "left_stride_mean_s": 0.3,
    "right_stride_mean_s": 0.3,
    "stride_time_asymmetry": 0.25,
    "stance_fraction_asymmetry": 0.25,
    "left_normalized_force_p95": -0.15,
    "right_normalized_force_p95": -0.15,
    "left_normalized_force_iqr": -0.1,
    "right_normalized_force_iqr": -0.1,
    "left_normalized_mean_load": 0.0,
    "right_normalized_mean_load": 0.0,
}
BIAS = 0.5  # medians sit below 0 on the PD-pointing features; PD is the majority class


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    w = np.zeros(len(features))
    for name, val in WEIGHTS.items():
        if name in idx:
            w[idx[name]] = val
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    W0[cidx["parkinsons"]] = w / 2
    W0[cidx["control"]] = -w / 2
    b[cidx["parkinsons"]] = BIAS / 2
    b[cidx["control"]] = -BIAS / 2
    return {"W0": W0, "b": b}
