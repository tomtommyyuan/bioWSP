import numpy as np

# Hand-set logistic-style model for CAP >= 274 dB/m (hepatic steatosis).
# score = logit of steatosis. Linear terms go into W0; log / saturating
# transforms of skewed labs are built from ReLU hinges in the hidden layer.

# Linear terms (logit change per unit of the raw feature)
LINEAR = {
    "waist_circumference": 0.055,   # central adiposity: strongest single predictor
    "BMI": 0.06,
    "height": -0.015,               # for equal waist/BMI, taller -> lower waist/height
    "hip_circumference": -0.015,    # gluteal vs visceral fat at equal waist
    "male": 0.35,
    "told_diabetes": 0.5,
    "told_borderline_diabetes": 0.35,
    "uric_acid": 0.10,
    "WBC": 0.03,
    "total_bilirubin": -0.25,
}

# Piecewise-linear transforms: (feature, knots, function, weight).
# f is interpolated between knots, constant below the first and above the last.
PIECEWISE = [
    ("triglycerides", [40, 70, 110, 170, 260, 400, 600], np.log, 0.90),
    ("ALT", [8, 13, 20, 30, 45, 70, 120], np.log, 0.90),
    ("AST", [12, 17, 23, 32, 50, 90], np.log, -0.60),
    ("GGT", [8, 14, 22, 35, 60, 110, 200], np.log, 0.35),
    ("serum_glucose", [75, 90, 105, 125, 160, 250], np.log, 0.40),
    ("HbA1c", [4.8, 5.4, 5.8, 6.5, 8.0, 10.0], None, None),  # custom below
    ("age", [12, 25, 40, 60, 75], None, None),               # custom below
]

# Custom piecewise-linear values at knots (logit contributions)
HBA1C_VALUES = [0.0, 0.25, 0.50, 0.80, 1.00, 1.10]
AGE_VALUES = [0.0, 0.20, 0.45, 0.80, 0.70]

# Typical-person reference used to set the intercept
REF = {
    "waist_circumference": 96.7, "BMI": 27.85, "height": 166, "hip_circumference": 103.3,
    "male": 0.49, "told_diabetes": 0.115, "told_borderline_diabetes": 0.029,
    "uric_acid": 5.2, "WBC": 6.8, "total_bilirubin": 0.4,
    "triglycerides": 105, "ALT": 17, "AST": 19, "GGT": 19, "serum_glucose": 92,
    "HbA1c": 5.5, "age": 45,
}
REF_LOGIT = -0.55  # median person somewhat below the 274 dB/m cut-off (~40% prevalence)


def _interp(x, knots, vals):
    return float(np.interp(x, knots, vals))


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("cap_274_or_more")

    w = np.zeros(n)
    hidden_rows, hidden_bias, hidden_out = [], [], []
    ref_logit = 0.0

    for name, coef in LINEAR.items():
        w[idx[name]] += coef
        ref_logit += coef * REF[name]

    for name, knots, fn, weight in PIECEWISE:
        if name == "HbA1c":
            vals = HBA1C_VALUES
        elif name == "age":
            vals = AGE_VALUES
        else:
            vals = [weight * fn(k) for k in knots]
        knots = list(map(float, knots))
        slopes = [(vals[k + 1] - vals[k]) / (knots[k + 1] - knots[k]) for k in range(len(knots) - 1)]
        slopes.append(0.0)  # flat above last knot
        prev = 0.0
        # f(x) = vals[0] + sum_k (s_k - s_{k-1}) * relu(x - t_k)
        for k in range(len(knots)):
            ds = slopes[k] - prev
            prev = slopes[k]
            if ds == 0.0:
                continue
            row = np.zeros(n)
            row[idx[name]] = 1.0
            hidden_rows.append(row)
            hidden_bias.append(-knots[k])
            hidden_out.append(ds)
        # constant vals[0] cancels in the centring via the reference logit
        ref_logit += _interp(REF[name], knots, vals) - vals[0]

    H = len(hidden_rows)
    assert 1 <= H <= 64, H
    W1 = np.array(hidden_rows)
    b1 = np.array(hidden_bias)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(hidden_out)

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    b[pos] = REF_LOGIT - ref_logit

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
