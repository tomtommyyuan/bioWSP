import numpy as np


def build(features, classes):
    """Return deterministic, hand-set weights; no fitting or external inputs.

    The patient-minus-control score is
        0.35 + max(temporal, -0.5) + max(support, -1.0).
    Names, rather than positions, determine all input and class assignments.
    """
    idx = {name: i for i, name in enumerate(features)}
    coefficient = np.zeros(len(features), dtype=np.float64)
    for foot in ("left", "right"):
        # Modest evidence from slower and more irregular stride cycles.
        coefficient[idx[foot + "_stride_mean_s"]] = 0.25
        coefficient[idx[foot + "_stride_cv"]] = 0.25
        # Longer support and reduced force contrast describe cautious gait.
        coefficient[idx[foot + "_stance_fraction"]] = 0.75
        coefficient[idx[foot + "_normalized_force_p95"]] = -0.50
        coefficient[idx[foot + "_normalized_force_iqr"]] = -0.25
    coefficient[idx["stride_time_asymmetry"]] = 0.25
    coefficient[idx["stance_fraction_asymmetry"]] = 0.25
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    patient = classes.index("parkinsons")
    control = classes.index("control")
    w0[patient] = coefficient / 2.0
    w0[control] = -coefficient / 2.0
    # Rounded training prevalence log-odds, log(58 / 41), split across logits.
    b[patient] = 0.175
    b[control] = -0.175
    # Patients need not show both phenotypes. Bound how much an apparently
    # healthy domain can cancel abnormalities in the other domain.
    temporal = np.zeros(len(features), dtype=np.float64)
    for foot in ("left", "right"):
        temporal[idx[foot + "_stride_mean_s"]] = 0.25
        temporal[idx[foot + "_stride_cv"]] = 0.25
    temporal[idx["stride_time_asymmetry"]] = 0.25
    support = coefficient - temporal
    # d + relu(floor - d) = max(d, floor), using one unit per domain.
    w1 = np.stack((-temporal, -support))
    b1 = np.array([-0.5, -1.0], dtype=np.float64)
    w2 = np.zeros((len(classes), 2), dtype=np.float64)
    w2[patient] = 0.5
    w2[control] = -0.5
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
