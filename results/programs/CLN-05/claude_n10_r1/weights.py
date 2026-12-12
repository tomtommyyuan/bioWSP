import numpy as np

# Hand-set log-odds (per unit of each feature) for ever having coronary heart
# disease or a heart attack, from cardiovascular epidemiology and the usual
# adjusted associations in BRFSS-type survey data. Nothing here is fitted.
COEF = {
    "Age": 0.27,             # per 5-year group; age is the dominant risk factor
    "Sex": 0.75,             # men have about twice the odds
    "GenHlth": 0.45,         # per step toward poor; strong marker of existing disease
    "HighBP": 0.55,
    "HighChol": 0.60,
    "Diabetes_binary": 0.40,
    "Stroke": 0.90,          # shared atherosclerosis
    "Smoker": 0.35,
    "DiffWalk": 0.30,
    "CholCheck": 0.50,       # contact with care -> diagnosis
    "AnyHealthcare": 0.10,
    "NoDocbcCost": 0.25,
    "PhysHlth": 0.006,       # per day
    "MentHlth": 0.003,       # per day
    "BMI": -0.005,           # little independent effect once BP/chol/diabetes are in
    "PhysActivity": -0.05,
    "Fruits": 0.0,
    "Veggies": -0.02,
    "HvyAlcoholConsump": -0.30,  # heavy drinkers report less CHD (sick quitters, selection)
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -7.4


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("chd_or_mi")
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for name, w in COEF.items():
        W0[pos, idx[name]] = w
    b[pos] = INTERCEPT
    return {"W0": W0, "b": b}
