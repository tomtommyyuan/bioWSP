import numpy as np

# Hand-set log-odds contributions for diabetes/prediabetes in BRFSS 2015 (UCI CDC Diabetes Health Indicators).
# Values reflect known epidemiology (adjusted associations): obesity, hypertension, dyslipidemia, age,
# self-rated health and male sex are the dominant risk factors; low income/education add modest risk.
# Having had a cholesterol check is a strong marker of diagnosis opportunity (undiagnosed people report "no").
# Heavy drinkers in this survey report less diabetes (reverse causation / sick-quitter effect).
LINEAR = {
    "HighBP": 0.75,
    "HighChol": 0.58,
    "CholCheck": 1.20,
    "BMI": 0.080,              # per kg/m^2; flattened at high BMI by hidden hinges below
    "Smoker": 0.00,
    "Stroke": 0.15,
    "HeartDiseaseorAttack": 0.25,
    "PhysActivity": -0.06,
    "Fruits": -0.04,
    "Veggies": -0.04,
    "HvyAlcoholConsump": -0.75,
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.03,
    "GenHlth": 0.55,           # per step toward "poor"
    "MentHlth": -0.004,
    "PhysHlth": -0.008,
    "DiffWalk": 0.12,
    "Sex": 0.27,
    "Age": 0.17,               # per 5-year group; flattened after 65-69 by a hinge below
    "Education": -0.03,
    "Income": -0.06,
}

# Hidden ReLU hinges: (feature, knot, output weight on the diabetes logit)
HINGES = [
    ("BMI", 35.0, -0.035),   # risk keeps rising above 35, but more slowly
    ("BMI", 45.0, -0.035),   # extreme self-reported BMIs: near-flat (many are data errors)
    ("Age", 10.0, -0.22),    # prevalence plateaus / dips after age 70 (survivor effect)
]

INTERCEPT = -8.7


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("diabetes")
    d = len(features)

    W0 = np.zeros((2, d))
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b = np.zeros(2)
    b[pos] = INTERCEPT

    H = len(HINGES)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, knot, w) in enumerate(HINGES):
        W1[h, idx[f]] = 1.0
        b1[h] = -knot
        W2[pos, h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
