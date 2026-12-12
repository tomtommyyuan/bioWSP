import numpy as np

# Hand-set log-odds (per unit of each feature's coding) for ever-reported CHD / myocardial infarction,
# from the epidemiology of cardiovascular disease in self-reported U.S. survey data (BRFSS-type
# mutually adjusted associations). Nothing here is fitted.
LOGODDS = {
    "Age": 0.255,              # per 5-year age group; CHD prevalence rises steeply with age
    "Sex": 0.75,           # men ~2x adjusted odds
    "HighBP": 0.55,
    "HighChol": 0.65,          # strongly linked (incl. statin treatment after diagnosis)
    "CholCheck": 0.50,         # people with CHD are almost always checked
    "Diabetes_binary": 0.35,
    "Stroke": 0.90,            # shared atherosclerotic disease
    "Smoker": 0.35,            # ever smoker
    "GenHlth": 0.50,           # per level worse self-rated health
    "DiffWalk": 0.30,
    "PhysHlth": 0.004,
    "MentHlth": 0.002,
    "NoDocbcCost": 0.25,
    "AnyHealthcare": 0.05,
    "PhysActivity": -0.03,
    "Fruits": 0.0,
    "Veggies": 0.0,
    "HvyAlcoholConsump": -0.25,  # heavy drinkers report less CHD (survivor / sick-quitter effects)
    "BMI": -0.004,             # little independent effect once BP/chol/diabetes/health are known
    "Education": -0.03,
    "Income": -0.05,
}
INTERCEPT = -7.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    w = np.zeros(len(features))
    for f, v in LOGODDS.items():
        w[idx[f]] = v
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    W0[cidx["chd_or_mi"]] = w
    b[cidx["chd_or_mi"]] = INTERCEPT
    return {"W0": W0, "b": b}
