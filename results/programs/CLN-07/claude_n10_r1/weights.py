import numpy as np

# Hand-set model for CAP >= 274 dB/m (hepatic steatosis), NHANES 2017-2020.
# Structure: a logistic-style score built like the Fatty Liver Index / HSI family:
#   adiposity (waist, BMI, waist-to-height, waist-to-hip), log triglycerides,
#   log ALT, log GGT, ALT>AST pattern, glycaemia (HbA1c, glucose, diabetes),
#   sex, age, uric acid.
# Logarithms and caps are made with ReLU hinge units (piecewise-linear).

# Median values from the TASK.md table (used only to centre the intercept).
MEDIANS = {
    'age': 45, 'male': 0.49, 'told_diabetes': 0, 'told_borderline_diabetes': 0,
    'ALT': 17, 'AST': 19, 'GGT': 19, 'triglycerides': 105, 'serum_glucose': 92,
    'HbA1c': 5.5, 'fasting_glucose': 101, 'uric_acid': 5.2, 'BMI': 27.85,
    'waist_circumference': 96.7, 'hip_circumference': 103.3, 'height': 166,
    'weight': 77.5, 'cholesterol': 178, 'WBC': 6.8, 'albumin': 4.1,
    'platelets': 243, 'total_bilirubin': 0.4,
}

PREVALENCE = 1912 / 4828


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    lin = np.zeros(D)          # linear part of the score
    hid_rows, hid_b, hid_w = [], [], []   # hidden ReLU units: w2 * relu(x[j] - k)

    def hinge(name, knot, w):
        r = np.zeros(D)
        r[idx[name]] = 1.0
        hid_rows.append(r)
        hid_b.append(-float(knot))
        hid_w.append(float(w))

    def log_pw(name, coef, knots):
        """coef * ln(clip(v, knots[0], knots[-1])), piecewise linear between knots."""
        prev = 0.0
        for i in range(len(knots) - 1):
            m = (np.log(knots[i + 1]) - np.log(knots[i])) / (knots[i + 1] - knots[i])
            hinge(name, knots[i], coef * (m - prev))
            prev = m
        hinge(name, knots[-1], coef * (0.0 - prev))

    # ---- adiposity (strongest determinant of CAP) ----
    lin[idx['waist_circumference']] += 0.075
    lin[idx['BMI']] += 0.060
    lin[idx['height']] += -0.020        # waist-to-height: same waist, taller -> less central fat
    lin[idx['hip_circumference']] += -0.015  # waist-to-hip: gluteal fat is "protective"

    # ---- lipids ----
    log_pw('triglycerides', 0.75, [40, 60, 90, 130, 190, 280, 450, 800])
    lin[idx['cholesterol']] += 0.002

    # ---- liver enzymes ----
    log_pw('ALT', 0.85, [8, 12, 17, 24, 35, 50, 80, 150])
    log_pw('AST', -0.45, [11, 15, 20, 28, 40, 70, 150])   # ALT/AST ratio > 1 typical of steatosis
    log_pw('GGT', 0.30, [8, 14, 22, 35, 60, 120, 300])

    # ---- glycaemia / insulin resistance ----
    lin[idx['told_diabetes']] += 0.45
    lin[idx['told_borderline_diabetes']] += 0.30
    lin[idx['HbA1c']] += 0.30
    hinge('HbA1c', 9.0, -0.30)  # cap effect above 9 %
    log_pw('serum_glucose', 0.50, [75, 90, 105, 130, 180, 300])
    # fasting glucose (half measured; missing filled with 95 = near-neutral)
    lin[idx['fasting_glucose']] += 0.002
    hinge('fasting_glucose', 250, -0.002)

    # ---- demographics ----
    lin[idx['male']] += 0.35
    lin[idx['age']] += 0.018
    hinge('age', 60, -0.025)  # plateau / slight fall in old age

    # ---- other metabolic markers ----
    lin[idx['uric_acid']] += 0.10
    lin[idx['WBC']] += 0.03
    hinge('WBC', 12, -0.03)
    lin[idx['platelets']] += 0.001

    W1 = np.array(hid_rows)
    b1 = np.array(hid_b)
    w2 = np.array(hid_w)
    H = W1.shape[0]
    assert H <= 64, H

    # centre: score of a "median" participant -> slightly below logit(prevalence)
    xm = np.zeros(D)
    for k, v in MEDIANS.items():
        xm[idx[k]] = v
    s_med = lin @ xm + w2 @ np.maximum(W1 @ xm + b1, 0)
    target = np.log(PREVALENCE / (1 - PREVALENCE)) - 0.1
    c = target - s_med

    i1 = classes.index('cap_274_or_more')
    i0 = 1 - i1
    W0 = np.zeros((2, D))
    W0[i1] = lin / 2
    W0[i0] = -lin / 2
    b = np.zeros(2)
    b[i1] = c / 2
    b[i0] = -c / 2
    W2 = np.zeros((2, H))
    W2[i1] = w2 / 2
    W2[i0] = -w2 / 2
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
