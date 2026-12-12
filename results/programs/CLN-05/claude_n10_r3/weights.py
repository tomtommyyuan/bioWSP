import numpy as np

# Hand-set log-odds coefficients for ever-reported CHD / MI (BRFSS _MICHD),
# from cardiovascular epidemiology and published adjusted odds ratios in
# BRFSS-type self-report data. Row 0 (no CHD) is all zeros; row 1 holds the
# log-odds, so score = logits[1] - logits[0] = linear predictor.
COEF = {
    "Age": 0.25,             # per 5-year band; dominant risk factor
    "Sex": 0.75,             # male
    "HighBP": 0.50,
    "HighChol": 0.60,
    "Diabetes_binary": 0.40,
    "Smoker": 0.35,
    "Stroke": 0.85,          # shared atherosclerotic disease
    "GenHlth": 0.45,         # per level (1 excellent .. 5 poor)
    "DiffWalk": 0.25,
    "PhysHlth": 0.006,       # per bad day
    "MentHlth": 0.004,
    "CholCheck": 0.60,       # people with CHD are nearly all monitored
    "BMI": 0.0,              # mostly mediated by BP/chol/diabetes
    "PhysActivity": -0.05,
    "Fruits": 0.0,
    "Veggies": 0.0,
    "HvyAlcoholConsump": -0.30,
    "AnyHealthcare": 0.15,
    "NoDocbcCost": 0.20,
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -7.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("chd_or_mi")
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for f, w in COEF.items():
        W0[pos, idx[f]] = w
    b[pos] = INTERCEPT
    return {"W0": W0, "b": b}
