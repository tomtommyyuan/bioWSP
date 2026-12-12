import numpy as np

# Hand-set log-odds contributions (per unit of the raw feature) for diabetes/prediabetes,
# based on published epidemiology of BRFSS-type self-report data.
LINEAR = {
    "HighBP": 0.75,
    "HighChol": 0.58,
    "CholCheck": 1.20,        # undiagnosed people rarely get labs -> diagnosis needs contact
    "BMI": 0.075,             # per kg/m^2 (saturates at high BMI, see hidden units)
    "Smoker": 0.0,
    "Stroke": 0.15,
    "HeartDiseaseorAttack": 0.25,
    "PhysActivity": -0.05,
    "Fruits": -0.03,
    "Veggies": -0.05,
    "HvyAlcoholConsump": -0.75,
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.02,
    "GenHlth": 0.55,          # per level (1 excellent .. 5 poor)
    "MentHlth": -0.004,
    "PhysHlth": -0.007,
    "DiffWalk": 0.12,
    "Sex": 0.27,              # male
    "Age": 0.16,              # per 5-year group (plateaus at oldest groups, see hidden units)
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -8.3

# Piecewise-linear corrections: (feature, knot, slope change)
HINGES = [
    ("BMI", 35.0, -0.045),    # risk per BMI unit flattens in severe obesity
    ("BMI", 45.0, -0.025),    # and flattens further (implausible self-reports)
    ("Age", 10.0, -0.10),     # age gradient weakens after ~65
    ("Age", 12.0, -0.12),     # and reverses slightly at 80+ (survivor effect)
    ("GenHlth", 3.0, -0.15),  # fair -> poor adds less than excellent -> good
    ("BMI", 25.0, 0.02),      # risk climbs faster once overweight
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("diabetes")
    n = len(features)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[pos, idx[f]] = w
    b[pos] = INTERCEPT

    H = len(HINGES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, knot, slope) in enumerate(HINGES):
        W1[h, idx[f]] = 1.0
        b1[h] = -knot
        W2[pos, h] = slope
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
