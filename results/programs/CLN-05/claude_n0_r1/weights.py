import numpy as np

# Hand-set log-odds ratios (per unit of each feature) for ever-reported CHD / MI,
# based on published cardiovascular epidemiology and known multivariable
# associations in BRFSS self-report data. No fitting of any kind.
COEF = {
    "Age": 0.27,               # per 5-year age group: strongest predictor
    "Sex": 0.70,               # male OR ~2
    "HighBP": 0.55,            # adjusted OR ~1.7
    "HighChol": 0.60,          # adjusted OR ~1.8 (also treated after a CHD diagnosis)
    "CholCheck": 0.60,         # nearly everyone with CHD has had lipids checked
    "Smoker": 0.35,            # ever-smoker OR ~1.4
    "Stroke": 0.95,            # shared atherosclerosis, OR ~2.5
    "Diabetes_binary": 0.40,   # adjusted OR ~1.5
    "DiffWalk": 0.35,          # functional limitation (angina, HF)
    "GenHlth": 0.45,           # per level worse self-rated health
    "PhysHlth": 0.006,         # per bad physical-health day
    "MentHlth": 0.004,         # per bad mental-health day
    "NoDocbcCost": 0.25,       # cost barriers / low SES
    "AnyHealthcare": 0.15,     # coverage -> diagnosis ascertainment (Medicare)
    "HvyAlcoholConsump": -0.30,  # heavy drinkers in surveys: healthier / quit after MI
    "PhysActivity": -0.05,     # mostly captured by GenHlth / DiffWalk
    "Fruits": 0.0,
    "Veggies": 0.0,
    "BMI": 0.005,              # weak once BP, lipids and diabetes are in
    "Education": -0.04,        # SES gradient
    "Income": -0.06,           # SES gradient
}
INTERCEPT = -7.5  # puts the typical respondent near logit -2.5 (prevalence ~9%)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("chd_or_mi")
    n = len(features)

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, c in COEF.items():
        W0[pos, idx[f]] = c
    b[pos] = INTERCEPT

    # Hidden units for nonlinearities:
    #  h0 = relu(7 - Age): extra steepness of risk below age 50 (very rare in the young)
    #  h1 = relu(Age - 9 + 13*(Sex - 1)) = male only, relu(Age - 9): male excess
    #       risk attenuates at older ages
    #  h2 = relu(22 - BMI): low BMI in adults often reflects frailty / illness
    H = 3
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))

    W1[0, idx["Age"]] = -1.0
    b1[0] = 7.0
    W2[pos, 0] = -0.12

    W1[1, idx["Age"]] = 1.0
    W1[1, idx["Sex"]] = 13.0
    b1[1] = -9.0 - 13.0
    W2[pos, 1] = -0.08

    W1[2, idx["BMI"]] = -1.0
    b1[2] = 22.0
    W2[pos, 2] = 0.03

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
