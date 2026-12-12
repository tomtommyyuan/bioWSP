import numpy as np

# Hand-set risk score for liver stiffness >= 8 kPa (log-odds units, all put on logits[1]).
# Each lab / body measure contributes a piecewise-linear function f(v) defined by its values at
# knots; f is flat below the first knot and above the last one, so outliers saturate.
# f(v) = f(k0) + sum_i (s_i - s_{i-1}) * relu(v - k_i), with s_{-1} = 0 and the slope after the
# last knot = 0. One hidden unit per knot.


def _ln(k, ref, scale):
    return [scale * np.log(v / ref) for v in k]


PIECEWISE = {
    # liver injury / fibrosis markers (roughly log-shaped)
    'AST': ([15, 25, 40, 70, 150, 300], _ln([15, 25, 40, 70, 150, 300], 25, 1.1)),
    'ALT': ([10, 25, 50, 100, 250], _ln([10, 25, 50, 100, 250], 25, 0.35)),
    'GGT': ([10, 25, 50, 100, 250, 600], _ln([10, 25, 50, 100, 250, 600], 25, 0.55)),
    # low platelets: portal hypertension / reduced thrombopoietin; little gain above normal
    'platelets': ([50, 100, 150, 200, 250, 400],
                  [1.1 * np.log(250 / 50), 1.1 * np.log(250 / 100), 1.1 * np.log(250 / 150),
                   1.1 * np.log(250 / 200), 0.0, -0.25]),
    # synthetic function / cirrhosis
    'albumin': ([3.0, 3.5, 4.0, 4.5], [1.2, 0.6, 0.15, -0.1]),
    'total_bilirubin': ([0.8, 1.5, 3.0], [0.0, 0.3, 0.7]),
    'ALP': ([60, 100, 200, 400], [0.0, 0.15, 0.45, 0.7]),
    'globulin': ([3.0, 3.5, 4.5], [0.0, 0.15, 0.5]),
    'RDW': ([13.5, 18.0], [0.0, 0.4]),
    # metabolic: diabetes / insulin resistance / adiposity (NAFLD-driven stiffness)
    'HbA1c': ([5.4, 5.7, 6.5, 8.0, 10.0], [0.0, 0.1, 0.45, 0.8, 1.0]),
    'serum_glucose': ([100, 200], [0.0, 0.25]),
    'fasting_glucose': ([100, 200], [0.0, 0.2]),
    'waist_circumference': ([80, 95, 110, 125, 145], [0.0, 0.5, 1.1, 1.8, 2.6]),
    'BMI': ([25, 30, 35, 40, 50], [0.0, 0.05, 0.25, 0.55, 1.0]),
    'triglycerides': ([80, 150, 300], [0.0, 0.1, 0.25]),
}

LINEAR = {
    'age': 0.015,          # per year (range 18-80)
    'male': 0.25,
    'told_diabetes': 0.7,
    'told_borderline_diabetes': 0.25,
    'uric_acid': 0.05,     # per mg/dL
    'MCV': 0.01,           # per fL (macrocytosis ~ alcohol)
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    d = len(features)
    pos = classes.index('lsm_8_or_more')

    W0 = np.zeros((2, d))
    b = np.zeros(2)
    rows, b1, w2 = [], [], []

    for name, w in LINEAR.items():
        W0[pos, idx[name]] += w

    for name, (knots, vals) in PIECEWISE.items():
        knots = [float(k) for k in knots]
        vals = [float(v) for v in vals]
        slopes = [(vals[i + 1] - vals[i]) / (knots[i + 1] - knots[i]) for i in range(len(knots) - 1)]
        slopes = [0.0] + slopes + [0.0]
        b[pos] += vals[0]
        for i, k in enumerate(knots):
            r = np.zeros(d)
            r[idx[name]] = 1.0
            rows.append(r)
            b1.append(-k)
            w2.append(slopes[i + 1] - slopes[i])

    # centre the score roughly (does not affect ranking)
    b[pos] -= 4.5

    H = len(rows)
    W1 = np.array(rows)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(w2)
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': np.array(b1), 'W2': W2}
