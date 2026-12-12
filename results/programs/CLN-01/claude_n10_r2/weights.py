import numpy as np

# Hand-set log-odds contributions (per unit of the raw feature) for
# diabetes/prediabetes, based on the epidemiology of type 2 diabetes in U.S.
# adults and the typical size of associations seen in BRFSS-type surveys.
LINEAR = {
    "HighBP": 0.75,            # hypertension: strong comorbidity
    "HighChol": 0.60,          # dyslipidemia / statin use
    "CholCheck": 1.20,         # screened people are much more likely diagnosed
    "BMI": 0.075,              # per kg/m^2 (slope reduced at high BMI below)
    "Smoker": 0.0,
    "Stroke": 0.15,
    "HeartDiseaseorAttack": 0.25,
    "PhysActivity": -0.05,
    "Fruits": -0.03,
    "Veggies": -0.05,
    "HvyAlcoholConsump": -0.75, # heavy drinkers report less diabetes in BRFSS
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.03,
    "GenHlth": 0.55,           # per level (1 excellent .. 5 poor)
    "MentHlth": -0.003,
    "PhysHlth": -0.005,        # mostly captured by GenHlth / DiffWalk
    "DiffWalk": 0.12,
    "Sex": 0.27,               # male
    "Age": 0.16,               # per 5-year group (flattened at oldest below)
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -8.0

# Piecewise-linear corrections via ReLU hidden units: (feature, knot, slope change)
HINGES = [
    ("BMI", 35.0, -0.035),     # risk keeps rising but more slowly in severe obesity
    ("BMI", 50.0, -0.030),     # extreme / implausible self-reported BMI
    ("Age", 10.0, -0.10),      # prevalence plateaus after 65-69
    ("Age", 12.0, -0.15),      # and dips at 80+ (survivor effect)
]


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
    for k, (f, knot, slope) in enumerate(HINGES):
        W1[k, idx[f]] = 1.0
        b1[k] = -knot
        W2[pos, k] = slope

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
