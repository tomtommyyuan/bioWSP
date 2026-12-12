import numpy as np

# Hand-set model for CAP >= 274 dB/m (hepatic steatosis), in the spirit of the
# Fatty Liver Index / Hepatic Steatosis Index, with log-transforms of the skewed
# labs (TG, ALT, AST, GGT) approximated piecewise-linearly by ReLU hidden units.
# All numbers are prior knowledge, not fitted.

# coefficient on ln(value), and knots for the piecewise-linear log (flat below
# the first knot and above the last one, so outliers cannot dominate).
LOG_TERMS = {
    "triglycerides": (0.85, [35, 50, 75, 110, 160, 230, 350, 600]),
    "ALT":           (0.90, [7, 11, 16, 23, 33, 48, 70, 110, 160]),
    "AST":           (-0.65, [10, 14, 19, 25, 33, 45, 65, 100]),
    "GGT":           (0.35, [7, 11, 17, 26, 40, 65, 110, 200]),
}

# linear terms (logit per unit)
LINEAR = {
    "waist_circumference": 0.055,
    "BMI": 0.070,
    "hip_circumference": -0.015,   # at fixed waist, larger hips = less central fat
    "male": 0.30,
    "told_diabetes": 0.50,
    "told_borderline_diabetes": 0.35,
    "HbA1c": 0.30,
    "serum_glucose": 0.003,
    "uric_acid": 0.12,
    "WBC": 0.04,
    "cholesterol": 0.002,
    "total_bilirubin": -0.20,
    "age": 0.020,
}

# hinge terms: (feature, knot, delta slope)
HINGES = [
    ("age", 60.0, -0.030),        # age effect rises to ~60, then declines slightly
    ("HbA1c", 9.0, -0.30),        # cap glycaemia effect
    ("serum_glucose", 250.0, -0.003),
]

# reference participant (training medians) and the score assigned to them:
# ~40% prevalence, so the median person sits a bit below the decision boundary.
REFERENCE = {
    "age": 45, "male": 0.49, "told_diabetes": 0, "told_borderline_diabetes": 0,
    "ALT": 17, "AST": 19, "GGT": 19, "triglycerides": 105, "HbA1c": 5.5,
    "serum_glucose": 92, "uric_acid": 5.2, "WBC": 6.8, "cholesterol": 178,
    "total_bilirubin": 0.4, "waist_circumference": 96.7, "BMI": 27.85,
    "hip_circumference": 103.3,
}
REFERENCE_SCORE = -0.35


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("cap_274_or_more")

    w = np.zeros(n)
    hidden_rows, hidden_b, hidden_out = [], [], []
    const = 0.0

    for name, coef in LINEAR.items():
        w[idx[name]] += coef

    for name, knot, delta in HINGES:
        r = np.zeros(n)
        r[idx[name]] = 1.0
        hidden_rows.append(r)
        hidden_b.append(-knot)
        hidden_out.append(delta)

    for name, (c, knots) in LOG_TERMS.items():
        k = np.asarray(knots, float)
        const += c * np.log(k[0])
        slopes = c * np.diff(np.log(k)) / np.diff(k)
        slopes = np.append(slopes, 0.0)   # flat above last knot
        prev = 0.0
        for kn, s in zip(k, slopes):
            r = np.zeros(n)
            r[idx[name]] = 1.0
            hidden_rows.append(r)
            hidden_b.append(-kn)
            hidden_out.append(s - prev)
            prev = s

    W1 = np.array(hidden_rows)
    b1 = np.array(hidden_b)
    h_out = np.array(hidden_out)

    # intercept so that the reference participant gets REFERENCE_SCORE
    x_ref = np.zeros(n)
    for name, v in REFERENCE.items():
        x_ref[idx[name]] = v
    raw = w @ x_ref + const + h_out @ np.maximum(W1 @ x_ref + b1, 0.0)
    bias = const + REFERENCE_SCORE - raw

    # put the score on the positive-class logit, half/half for symmetry
    W0 = np.zeros((2, n))
    W0[pos] = w / 2
    W0[1 - pos] = -w / 2
    b = np.zeros(2)
    b[pos] = bias / 2
    b[1 - pos] = -bias / 2
    W2 = np.zeros((2, len(h_out)))
    W2[pos] = h_out / 2
    W2[1 - pos] = -h_out / 2

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
