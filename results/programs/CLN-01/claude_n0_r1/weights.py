import numpy as np

# Hand-set log-odds coefficients for diabetes/prediabetes (BRFSS 2015), from
# published epidemiology of self-reported diabetes in U.S. adults.
LINEAR = {
    "HighBP": 0.75,            # hypertension: strong comorbidity (OR ~2)
    "HighChol": 0.58,          # dyslipidemia (OR ~1.8)
    "CholCheck": 1.20,         # never-screened people are rarely diagnosed
    "BMI": 0.065,              # per kg/m^2 (bent by hinges below)
    "Smoker": 0.0,             # weak/null once other factors are included
    "Stroke": 0.18,
    "HeartDiseaseorAttack": 0.25,
    "PhysActivity": -0.05,
    "Fruits": -0.03,
    "Veggies": -0.05,
    "HvyAlcoholConsump": -0.70,  # heavy drinkers report much less diabetes
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.03,
    "GenHlth": 0.55,           # per level (1 excellent .. 5 poor); strongest single signal
    "MentHlth": -0.004,
    "PhysHlth": -0.007,
    "DiffWalk": 0.12,
    "Sex": 0.27,               # men slightly higher
    "Age": 0.14,               # per 5-year band (bent by hinge below)
    "Education": -0.03,
    "Income": -0.06,           # per income band
}
INTERCEPT = -7.6

# Hinges: (feature, knot, weight on relu(x - knot))
HINGES = [
    ("BMI", 35.0, -0.025),   # slope flattens in severe obesity
    ("BMI", 48.0, -0.040),   # ~flat beyond 48 (and implausible extreme values)
    ("Age", 11.0, -0.20),    # prevalence plateaus/declines after ~70-74
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("diabetes")
    neg = 1 - pos
    d = len(features)

    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b[pos] = INTERCEPT

    H = len(HINGES)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, knot, w) in enumerate(HINGES):
        W1[h, idx[f]] = 1.0
        b1[h] = -knot
        W2[pos, h] = w
    _ = neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
