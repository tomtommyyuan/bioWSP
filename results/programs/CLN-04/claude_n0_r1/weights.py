import numpy as np

# Hand-set logistic-style score for liver stiffness >= 8 kPa (VCTE) in U.S. adults.
# score = logits[1] - logits[0]; all contributions are written into the class-1 row.
# The hidden layer is used only to build fixed nonlinear transforms of single inputs:
# clipped linear terms (robust to extreme values) and piecewise-linear log transforms.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("lsm_8_or_more")

    w0 = np.zeros(D)          # direct linear part of the score
    units = []                # (feature_index, threshold, output_weight) -> w2 * relu(x - thr)
    const = 0.0               # accumulated constant for the score

    def lin(name, coef, ref):
        nonlocal const
        w0[idx[name]] += coef
        const -= coef * ref

    def clipped(name, coef, ref, lo, hi):
        # coef * (clip(x, lo, hi) - ref) = coef*(lo - ref) + coef*relu(x-lo) - coef*relu(x-hi)
        nonlocal const
        const += coef * (lo - ref)
        units.append((idx[name], lo, coef))
        units.append((idx[name], hi, -coef))

    def logpw(name, coef, ref, knots):
        # coef * (L(x) - log(ref)), L = piecewise-linear interpolation of log between knots,
        # flat (clipped) below the first and above the last knot.
        nonlocal const
        k = np.asarray(knots, float)
        lk = np.log(k)
        slopes = list(np.diff(lk) / np.diff(k)) + [0.0]
        const += coef * (lk[0] - np.log(ref))
        prev = 0.0
        for kk, s in zip(k, slopes):
            units.append((idx[name], kk, coef * (s - prev)))
            prev = s

    # --- demographics / diabetes ---
    lin("age", 0.012, 50.0)
    lin("male", 0.35, 0.0)
    lin("told_diabetes", 0.75, 0.0)
    lin("told_borderline_diabetes", 0.30, 0.0)
    clipped("HbA1c", 0.25, 5.5, 5.0, 10.0)

    # --- adiposity (strongest driver of elevated LSM in the general population) ---
    clipped("BMI", 0.06, 28.0, 17.0, 60.0)
    clipped("waist_circumference", 0.03, 100.0, 65.0, 165.0)
    # missing waist is imputed as 88 cm; neutralise that so missing ~ reference (100 cm)
    w0[idx["waist_circumference_missing"]] += 0.03 * (100.0 - 88.0)

    # --- liver injury markers (log scale, capped) ---
    logpw("AST", 1.2, 25.0, [12, 16, 20, 25, 30, 38, 50, 70, 100, 150, 250, 400])
    logpw("GGT", 0.5, 25.0, [8, 12, 18, 25, 40, 65, 110, 200, 400, 800])
    logpw("ALT", 0.2, 25.0, [8, 15, 25, 45, 80, 150, 300])
    logpw("triglycerides", 0.15, 120.0, [40, 70, 120, 200, 350, 700])

    # --- synthetic function / portal hypertension ---
    # platelets: mild linear effect over 150-450, steeper below 150 (hypersplenism)
    clipped("platelets", -0.003, 250.0, 150.0, 450.0)
    clipped("platelets", -0.012, 150.0, 40.0, 150.0)
    clipped("albumin", -0.5, 4.2, 2.5, 5.2)
    clipped("total_bilirubin", 0.25, 0.6, 0.6, 3.0)
    clipped("globulin", 0.2, 2.8, 2.0, 4.5)

    # Intercept: reference adult (age 50, BMI 28, waist 100 cm, normal labs) ~ 8% risk.
    intercept = -2.45

    H = len(units)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (fi, thr, wout) in enumerate(units):
        W1[h, fi] = 1.0
        b1[h] = -thr
        W2[pos, h] = wout

    W0 = np.zeros((2, D))
    W0[pos] = w0
    b = np.zeros(2)
    b[pos] = intercept + const

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
