import numpy as np

# Hand-set log-odds contributions for diabetes/prediabetes (BRFSS 2015),
# based on known epidemiology (adjusted odds ratios from survey studies).
LINEAR = {
    "HighBP": 0.75,              # OR ~2.1 adjusted
    "HighChol": 0.58,            # OR ~1.8
    "CholCheck": 1.20,           # diagnosis requires contact with care; strong ascertainment effect
    "BMI": 0.075,                # per kg/m^2 in the 22-40 range (shaped by hidden units)
    "Smoker": 0.0,
    "Stroke": 0.17,
    "HeartDiseaseorAttack": 0.25,
    "PhysActivity": -0.05,
    "Fruits": -0.03,
    "Veggies": -0.05,
    "HvyAlcoholConsump": -0.70,  # heavy drinkers report markedly less diabetes
    "AnyHealthcare": 0.05,
    "NoDocbcCost": 0.03,
    "GenHlth": 0.55,             # per level; strongest self-report marker
    "MentHlth": -0.004,
    "PhysHlth": -0.006,
    "DiffWalk": 0.12,
    "Sex": 0.26,                 # men higher given BMI/age
    "Age": 0.16,                 # per 5-year band (flattened at old age by hidden unit)
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -8.4

# Piecewise-linear corrections: (feature, knot, direction, weight)
# unit = relu(direction * (x - knot)); contributes weight * unit to the score.
HINGES = [
    ("BMI", 40.0, +1.0, -0.045),   # slope flattens at very high BMI
    ("BMI", 22.0, -1.0, -0.040),   # below 22 risk is near its floor (slope ~0.035)
    ("Age", 10.0, +1.0, -0.20),    # risk plateaus / dips after 65-69 (survivorship)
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
    for h, (f, knot, sgn, w) in enumerate(HINGES):
        W1[h, idx[f]] = sgn
        b1[h] = -sgn * knot
        W2[pos, h] = w
    _ = neg
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
