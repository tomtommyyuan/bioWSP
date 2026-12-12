import numpy as np

# Hand-set log-odds coefficients for ever-reported CHD / MI (BRFSS _MICHD),
# from cardiovascular epidemiology (age, male sex, hypertension, dyslipidaemia,
# diabetes, smoking, prior stroke, poor self-rated health and functional
# limitation, low socioeconomic status).  Nothing is fitted.
COEF = {
    "Diabetes_binary": 0.35,
    "HighBP": 0.60,
    "HighChol": 0.65,
    "CholCheck": 0.50,      # diagnosed CHD patients almost all have lipids checked
    "BMI": 0.0,             # handled by hinge units below
    "Smoker": 0.35,
    "Stroke": 0.90,
    "PhysActivity": -0.05,
    "Fruits": 0.0,
    "Veggies": -0.02,
    "HvyAlcoholConsump": -0.30,  # heavy drinkers in surveys are healthier/younger; also sick quitters
    "AnyHealthcare": 0.10,
    "NoDocbcCost": 0.20,
    "GenHlth": 0.50,
    "MentHlth": 0.003,
    "PhysHlth": 0.005,
    "DiffWalk": 0.30,
    "Sex": 0.95,            # male; reduced at older ages by an interaction unit
    "Age": 0.27,            # per 5-year band
    "Education": -0.03,
    "Income": -0.06,
}
INTERCEPT = -7.6


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("chd_or_mi")

    W0 = np.zeros((2, n))
    for f, c in COEF.items():
        W0[pos, idx[f]] = c
    b = np.zeros(2)
    b[pos] = INTERCEPT

    # hidden units: (weights dict, bias, output weight on positive logit)
    units = [
        # male excess risk shrinks at older ages: relu(Age - 9 + 13*(Sex-1)) = male*(Age-9)+
        ({"Age": 1.0, "Sex": 13.0}, -22.0, -0.10),
        # obesity: mild extra risk above BMI 30
        ({"BMI": 1.0}, -30.0, 0.012),
        # underweight / low BMI: mild extra risk (frailty) below BMI 20
        ({"BMI": -1.0}, 20.0, 0.03),
        # risk curve flattens at the very youngest ages (age bands 1-3 roughly equal, very low)
        ({"Age": -1.0}, 3.0, 0.10),
    ]
    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (w, bias, out) in enumerate(units):
        for f, c in w.items():
            W1[h, idx[f]] = c
        b1[h] = bias
        W2[pos, h] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
