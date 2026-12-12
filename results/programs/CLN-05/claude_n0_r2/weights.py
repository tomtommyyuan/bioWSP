import numpy as np

# Hand-set log-odds (per unit of each input) for ever-reported CHD / myocardial infarction
# in BRFSS adults, from prior epidemiological knowledge (no fitting). Values are
# approximate *adjusted* log-odds ratios: the many correlated risk markers
# (age, general health, hypertension, cholesterol, diabetes, stroke) share credit.
COEF = {
    "Diabetes_binary": 0.35,   # diabetes, OR ~1.4 after adjusting for BP/chol
    "HighBP": 0.55,            # hypertension, OR ~1.7
    "HighChol": 0.60,          # diagnosed high cholesterol (also reflects statin-treated CHD patients)
    "CholCheck": 0.50,         # people with CHD are nearly always checked
    "BMI": 0.0,                # handled by hidden units (mild U shape); mostly mediated by BP/DM/chol
    "Smoker": 0.35,            # ever smoker, OR ~1.4
    "Stroke": 0.90,            # shared atherosclerosis, OR ~2.5
    "PhysActivity": -0.05,
    "Fruits": 0.0,
    "Veggies": 0.0,
    "HvyAlcoholConsump": -0.25,  # heavy drinkers in surveys are healthier survivors / sick people quit
    "AnyHealthcare": 0.10,     # diagnosis requires contact with care
    "NoDocbcCost": 0.25,
    "GenHlth": 0.45,           # per level (1 excellent .. 5 poor); strongest non-age marker
    "MentHlth": 0.003,         # per day
    "PhysHlth": 0.008,         # per day
    "DiffWalk": 0.30,
    "Sex": 0.55,               # male; extra male excess at younger ages via hidden unit
    "Age": 0.24,               # per 5-year category (~log-linear rise in prevalence)
    "Education": -0.04,
    "Income": -0.07,
}

INTERCEPT = -6.9  # sets mean predicted prevalence to roughly 9% on a typical BRFSS mix


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)
    for f, c in COEF.items():
        w[idx[f]] = c

    pos = classes.index("chd_or_mi")
    neg = 1 - pos

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    b[pos] = INTERCEPT

    # Hidden units
    H = 3
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    # 1) Male excess risk is larger at younger ages: for men, relu(13 - Age); 0 for women.
    W1[0, idx["Sex"]] = 20.0
    W1[0, idx["Age"]] = -1.0
    b1[0] = -20.0 + 13.0
    W2[pos, 0] = 0.04
    # 2) Low BMI (frailty / illness-related weight loss): relu(22 - BMI)
    W1[1, idx["BMI"]] = -1.0
    b1[1] = 22.0
    W2[pos, 1] = 0.04
    # 3) Severe obesity adds a little beyond BP/DM/chol: relu(BMI - 35)
    W1[2, idx["BMI"]] = 1.0
    b1[2] = -35.0
    W2[pos, 2] = 0.01

    return {
        "W0": W0.astype(np.float64),
        "b": b.astype(np.float64),
        "W1": W1.astype(np.float64),
        "b1": b1.astype(np.float64),
        "W2": W2.astype(np.float64),
    }
