import numpy as np

# Hand-set score for CAP >= 274 dB/m. Everything goes into logits[1]; logits[0] stays 0,
# so score = logits[1]. Structure follows the Fatty Liver Index (log TG, log GGT, BMI, waist)
# extended with the ALT/AST balance (Hepatic Steatosis Index idea), glycaemia, uric acid,
# sex, age and the waist/hip contrast. Nonlinear terms (logs, saturations) are built as
# piecewise-linear curves from ReLU hinge units; each curve is flat outside its knot range,
# which also caps the influence of extreme lab values.

LINEAR = {
    "waist_circumference": 0.055,   # per cm, visceral adiposity: strongest single predictor
    "hip_circumference": -0.020,    # per cm, at fixed waist a larger hip = less central fat
    "uric_acid": 0.12,              # per mg/dL, metabolic syndrome marker
    "male": 0.25,
    "told_diabetes": 0.35,
    "told_borderline_diabetes": 0.30,
}


def _log_curve(coef, knots):
    return [(k, coef * np.log(k)) for k in knots]


CURVES = {
    # name: list of (knot, value); value interpolated linearly, constant outside the knots
    "BMI": [(15, 0.0), (25, 0.8), (35, 1.6), (45, 2.2), (60, 2.6)],
    "triglycerides": _log_curve(0.80, [30, 50, 75, 100, 150, 200, 300, 500, 800]),
    "GGT": _log_curve(0.45, [8, 12, 18, 25, 40, 70, 150, 300]),
    "ALT": _log_curve(0.90, [8, 12, 17, 25, 35, 50, 80, 150]),
    "AST": _log_curve(-0.70, [10, 14, 19, 25, 35, 50, 80, 150]),
    "HbA1c": [(4.8, 0.0), (5.4, 0.15), (5.7, 0.35), (6.5, 0.70), (8.0, 0.90), (10.0, 0.90)],
    "age": [(12, 0.0), (20, 0.05), (40, 0.35), (60, 0.65), (80, 0.55)],
    "serum_glucose": [(80, 0.0), (100, 0.10), (126, 0.25), (200, 0.35)],
}

# Typical (median) participant from the TASK.md table, used only to centre the score.
MEDIAN = {
    "age": 45, "male": 0.49, "told_diabetes": 0.0, "told_borderline_diabetes": 0.0,
    "ALT": 17, "AST": 19, "GGT": 19, "triglycerides": 105, "BMI": 27.85,
    "waist_circumference": 96.7, "hip_circumference": 103.3, "uric_acid": 5.2,
    "HbA1c": 5.5, "serum_glucose": 92,
}
# About 40% are positive, so the threshold sits a little above the median score.
MEDIAN_SCORE = -0.4


def _curve_value(points, x):
    ks = np.array([p[0] for p in points], float)
    vs = np.array([p[1] for p in points], float)
    return float(np.interp(x, ks, vs))


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("cap_274_or_more")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    hid_w, hid_b, out_w = [], [], []

    for name, w in LINEAR.items():
        W0[pos, idx[name]] = w

    const = 0.0
    for name, pts in CURVES.items():
        ks = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        slopes = [(vs[i + 1] - vs[i]) / (ks[i + 1] - ks[i]) for i in range(len(ks) - 1)] + [0.0]
        prev = 0.0
        const += vs[0]
        for k, s in zip(ks, slopes):
            row = np.zeros(n)
            row[idx[name]] = 1.0
            hid_w.append(row)
            hid_b.append(-float(k))
            out_w.append(s - prev)
            prev = s

    H = len(hid_w)
    W1 = np.array(hid_w)
    b1 = np.array(hid_b)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(out_w)

    # centre: score of the typical participant = MEDIAN_SCORE
    med = sum(LINEAR[k] * MEDIAN[k] for k in LINEAR)
    med += sum(_curve_value(CURVES[k], MEDIAN[k]) for k in CURVES)
    # hinge units output curve(x) - curve(first knot), hence the "- const"
    b[pos] = MEDIAN_SCORE - (med - const)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
