import numpy as np

# Hand-set score for liver stiffness >= 8 kPa (transient elastography) in U.S. adults.
# Every number is a prior from clinical knowledge; nothing is fitted.
#
# Each lab / body measure contributes a piecewise-linear curve (log-odds points),
# interpolated through hand-chosen (knot, value) pairs and flat outside the knots.
# A curve is realised with one hidden ReLU unit per knot: relu(x - k_i), whose
# weight to class 1 is the change of slope at that knot.

CURVES = {
    # AST: ~1.4 * log(AST / 25); the strongest lab marker of fibrosis/injury
    "AST": ([15, 20, 25, 30, 40, 60, 100, 200],
            [-0.70, -0.31, 0.0, 0.26, 0.66, 1.23, 1.94, 2.70]),
    # ALT: weak positive (steatohepatitis), much of its signal is shared with AST
    "ALT": ([10, 25, 50, 120],
            [-0.18, 0.0, 0.14, 0.30]),
    # GGT: ~0.6 * log(GGT / 25); NAFLD, alcohol, cholestasis
    "GGT": ([10, 20, 25, 40, 80, 160, 400],
            [-0.55, -0.13, 0.0, 0.28, 0.70, 1.11, 1.55]),
    # Platelets: low count = portal hypertension / advanced fibrosis
    "platelets": ([60, 100, 150, 200, 250, 350],
                  [2.0, 1.4, 0.8, 0.3, 0.0, -0.15]),
    # BMI: obesity is the dominant driver of high LSM in the general population
    "BMI": ([18, 23, 27, 32, 37, 45, 55],
            [-0.25, 0.0, 0.30, 0.70, 1.05, 1.50, 1.80]),
    # Waist: central adiposity, adds on top of BMI
    "waist_circumference": ([80, 140],
                            [0.0, 0.9]),
    # HbA1c: glycaemic burden beyond the diabetes answer
    "HbA1c": ([5.0, 5.7, 6.5, 8.0, 10.0],
              [-0.10, 0.0, 0.25, 0.50, 0.65]),
    # Albumin: low synthetic function
    "albumin": ([3.0, 4.6],
                [0.9, 0.0]),
    # Bilirubin: impaired clearance (mild elevations often Gilbert's, so modest)
    "total_bilirubin": ([0.4, 1.2, 3.0],
                        [0.0, 0.15, 0.6]),
    # ALP: cholestatic disease, congestion
    "ALP": ([50, 100, 200, 400],
            [0.0, 0.15, 0.5, 0.8]),
    # Creatinine: CKD / heart failure (congestion raises stiffness)
    "creatinine": ([0.8, 1.5, 4.0],
                   [0.0, 0.2, 0.5]),
    # Triglycerides: metabolic syndrome / steatosis
    "triglycerides": ([90, 300],
                      [0.0, 0.25]),
    # RDW: chronic liver disease, alcohol, congestion
    "RDW": ([13.0, 17.0],
            [0.0, 0.35]),
}

LINEAR = {
    "age": 0.015,              # per year
    "male": 0.30,
    "told_diabetes": 0.70,
    "told_borderline_diabetes": 0.25,
    "globulin": 0.25,          # per g/dL (polyclonal rise in cirrhosis)
    "uric_acid": 0.05,         # per mg/dL (metabolic syndrome)
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("lsm_8_or_more")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1_rows, b1, w2 = [], [], []

    bias = 0.0
    for name, (knots, vals) in CURVES.items():
        knots = np.asarray(knots, float)
        vals = np.asarray(vals, float)
        slopes = np.diff(vals) / np.diff(knots)
        slopes = np.concatenate([slopes, [0.0]])  # flat after the last knot
        prev = 0.0                                # flat before the first knot
        bias += vals[0]
        for k, s in zip(knots, slopes):
            row = np.zeros(n)
            row[idx[name]] = 1.0
            W1_rows.append(row)
            b1.append(-k)
            w2.append(s - prev)
            prev = s

    for name, w in LINEAR.items():
        W0[pos, idx[name]] = w

    # Intercept: sets the score of an average participant (age ~50, BMI ~29,
    # waist ~100, no diabetes, normal labs) near log-odds -2.3 (~10% prevalence).
    INTERCEPT = -5.35
    b[pos] = bias + INTERCEPT

    W1 = np.array(W1_rows)
    H = W1.shape[0]
    W2 = np.zeros((2, H))
    W2[pos] = np.array(w2)
    return {"W0": W0, "b": b, "W1": W1, "b1": np.array(b1), "W2": W2}
