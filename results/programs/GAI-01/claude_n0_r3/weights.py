import numpy as np

# Hand-set linear model: score = logit(parkinsons) - logit(control).
# Positive weight = feature value higher in Parkinson's disease than in controls.
PD_WEIGHTS = {
    # Rhythm variability: the most robust PD gait marker (Hausdorff et al.).
    "left_stride_cv": 1.0,
    "right_stride_cv": 1.0,
    # Longer stance / double support in PD (cautious, shuffling gait).
    "left_stance_fraction": 0.5,
    "right_stance_fraction": 0.5,
    # Stride time slightly longer in PD at usual pace (shorter, slower steps).
    "left_stride_mean_s": 0.3,
    "right_stride_mean_s": 0.3,
    # Reduced heel-strike / push-off peaks and a flatter force profile in PD.
    "left_normalized_force_p95": -0.5,
    "right_normalized_force_p95": -0.5,
    "left_normalized_force_iqr": -0.3,
    "right_normalized_force_iqr": -0.3,
    # Mean load: direction unclear, leave out.
    "left_normalized_mean_load": 0.0,
    "right_normalized_mean_load": 0.0,
    # Left-right asymmetry: PD is typically asymmetric (unilateral onset).
    "stride_time_asymmetry": 0.3,
    "stance_fraction_asymmetry": 0.4,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pd_, co = cidx["parkinsons"], cidx["control"]
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for name, w in PD_WEIGHTS.items():
        if name in idx:
            W0[pd_, idx[name]] = w
    # Centre so a subject at the training medians scores ~0 (58% PD base rate).
    b[pd_] = 0.8
    b[co] = 0.0
    return {"W0": W0, "b": b}
