import numpy as np

# Hand-set log-odds contributions for "diabetes or prediabetes" (per unit of each feature, as coded).
# Values reflect known BRFSS / epidemiological associations: adiposity, hypertension, dyslipidemia,
# age and self-rated health dominate; having had a cholesterol check is a strong marker of being
# screened (and thus diagnosed); heavy drinking is inversely associated in self-report surveys;
# lower income/education raise risk modestly; males slightly higher risk.
LINEAR = {
    "HighBP": 0.73,
    "HighChol": 0.57,
    "CholCheck": 1.20,
    "BMI": 0.065,
    "Smoker": 0.0,
    "Stroke": 0.15,
    "HeartDiseaseorAttack": 0.24,
    "PhysActivity": -0.05,
    "Fruits": -0.03,
    "Veggies": -0.04,
    "HvyAlcoholConsump": -0.72,
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.03,
    "GenHlth": 0.55,
    "MentHlth": -0.004,
    "PhysHlth": -0.007,
    "DiffWalk": 0.12,
    "Sex": 0.27,
    "Age": 0.155,
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -8.1

# Hidden ReLU units capturing known non-linearities (each: feature, threshold, weight on score).
#  - BMI: risk climbs steeply through the overweight/obese range but flattens at extreme
#    (often implausible, self-reported) values.
#  - Age: prevalence rises with age but plateaus in the oldest groups (survivorship).
#  - GenHlth: the jump from "excellent" to "very good"/"good" is a bit smaller than later steps; keep linear.
HIDDEN = [
    ("BMI", 40.0, -0.035),
    ("BMI", 55.0, -0.030),
    ("Age", 11.0, -0.12),
]


def build(features, classes):
    features = list(features)
    classes = list(classes)
    d = len(features)
    pos = classes.index("diabetes")
    neg = 1 - pos

    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[pos, features.index(name)] = w
    b[pos] = INTERCEPT

    H = len(HIDDEN)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (name, thr, w) in enumerate(HIDDEN):
        W1[h, features.index(name)] = 1.0
        b1[h] = -thr
        W2[pos, h] = w
    del neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
