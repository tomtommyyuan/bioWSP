import numpy as np

# Hand-set model of absolute bronchodilator response (post - pre FEV1, mL).
# Inputs are standardized (per training SD) except the missingness flags.

# mL change per +1 standardized unit (prior knowledge, deliberately shrunk
# because the target is noisy and the loss is MAE).
SLOPES = {
    "age_years": -15.0,              # older -> less reversible (fixed airway disease)
    "sex_code": -8.0,                # female -> smaller absolute mL response
    "height_cm": 5.0,                # bigger lungs -> bigger absolute response
    "baseline_fev1_ml": 0.0,         # redundant given FVC and ratio
    "baseline_fvc_ml": 35.0,         # absolute response scales with lung volume
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -5.0,  # low small-airway flow -> more to recover
    "baseline_fev1_fvc": -25.0,      # more obstruction -> more reversibility
    "ever_100_cigarettes": 0.0,
    "current_smoker": 5.0,           # acute bronchomotor tone in current smokers
    "wheeze_past_year": 15.0,        # asthma-like symptom -> reversible airways
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

# Standardized training medians (TASK.md table) used to anchor the intercept.
MEDIANS = {
    "age_years": 0.16, "sex_code": -0.79, "height_cm": -0.05,
    "baseline_fev1_ml": -0.02, "baseline_fvc_ml": -0.02,
    "baseline_pef_ml_s": -0.03, "baseline_fef25_75_ml_s": -0.15,
    "baseline_fev1_fvc": 0.15, "ever_100_cigarettes": 0.73,
    "current_smoker": -0.72, "wheeze_past_year": -0.54,
    "missing__ever_100_cigarettes": 0.0, "missing__current_smoker": 0.0,
}

TYPICAL_CHANGE = 140.0  # ~training median (143 mL), a touch lower for skew


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    for f, s in SLOPES.items():
        if f in idx:
            W0[0, idx[f]] = s

    # Hidden layer: extra reversibility in severe obstruction (ratio well below
    # the sample's typical value), a convex hinge on FEV1/FVC.
    H = 1
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    r = idx["baseline_fev1_fvc"]
    W1[0, r] = -1.0
    b1[0] = -1.0          # active when standardized ratio < -1
    W2[0, 0] = 20.0       # +20 mL per extra SD below -1

    med = np.array([MEDIANS.get(f, 0.0) for f in features])
    hidden_at_med = W2 @ np.maximum(W1 @ med + b1, 0.0)
    b = np.array([TYPICAL_CHANGE - float((W0 @ med)[0]) - float(hidden_at_med[0])])

    # Second hidden unit: floor the prediction at FLOOR mL when the linear part
    # (plus the hinge, which is >= 0) stacks many "small response" traits.
    # out = lin + relu(FLOOR - lin_part)  (lin_part excludes the hinge term,
    # so this is a slightly conservative floor).
    FLOOR = 40.0
    W1 = np.vstack([W1, -W0])
    b1 = np.concatenate([b1, [FLOOR - b[0]]])
    W2 = np.hstack([W2, [[1.0]]])

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
