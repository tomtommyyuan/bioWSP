import numpy as np

# Hand-set risk score for liver stiffness >= 8 kPa (VCTE) from routine labs / body measures.
# Score = logit of P(LSM >= 8 kPa). All contributions are centred on a typical U.S. adult
# so the intercept is roughly the baseline log-odds (~10% prevalence).
# Non-linear transforms (log of enzymes, caps, thresholds) are built with ReLU hidden units
# as piecewise-linear interpolations.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("lsm_8_or_more")
    neg = 1 - pos

    w_lin = np.zeros(D)          # linear contribution to score
    const = [0.0]                # constant contribution to score
    hid_rows, hid_b, hid_out = [], [], []

    def lin(name, coef, ref):
        w_lin[idx[name]] += coef
        const[0] -= coef * ref

    def pwl(name, knots, g, coef, ref, extrap_low=True):
        """Add coef * (G(x) - G(ref)) where G is the piecewise-linear interpolation of g
        through knots, flat above the last knot, linearly extrapolated below the first
        (or flat if extrap_low is False)."""
        knots = np.asarray(knots, float)
        vals = np.array([g(k) for k in knots])
        slopes = np.diff(vals) / np.diff(knots)
        j = idx[name]

        def G(x):
            return np.interp(x, knots, vals) if (x >= knots[0] or not extrap_low) \
                else vals[0] + slopes[0] * (x - knots[0])

        if extrap_low:
            # base: vals[0] + s0*(x-k0), then slope changes at k1..k_{n-1} (last -> flat)
            w_lin[j] += coef * slopes[0]
            const[0] += coef * (vals[0] - slopes[0] * knots[0])
            prev = slopes[0]
            for k, s in zip(knots[1:], list(slopes[1:]) + [0.0]):
                d = s - prev
                if d != 0:
                    r = np.zeros(D); r[j] = 1.0
                    hid_rows.append(r); hid_b.append(-k); hid_out.append(coef * d)
                prev = s
        else:
            # flat below k0: vals[0] + sum over knots of slope changes
            const[0] += coef * vals[0]
            prev = 0.0
            for k, s in zip(knots, list(slopes) + [0.0]):
                d = s - prev
                if d != 0:
                    r = np.zeros(D); r[j] = 1.0
                    hid_rows.append(r); hid_b.append(-k); hid_out.append(coef * d)
                prev = s
        const[0] -= coef * G(ref)

    ln = np.log

    # --- liver injury / fibrosis markers ---
    pwl("AST", [12, 16, 20, 25, 32, 45, 70, 120, 250], ln, 1.2, 21.0)
    pwl("ALT", [10, 15, 22, 32, 50, 90, 200], ln, 0.25, 21.0)
    pwl("GGT", [10, 15, 25, 40, 70, 130, 300, 600], ln, 0.55, 24.0)
    pwl("ALP", [40, 60, 85, 120, 200, 400], ln, 0.35, 75.0)
    # platelets: mild linear effect plus steep effect below ~160 (portal hypertension)
    pwl("platelets", [60, 100, 130, 160, 200, 260, 350],
        lambda p: -0.004 * p - 0.012 * max(160.0 - p, 0.0), 1.0, 240.0, extrap_low=False)
    pwl("albumin", [2.5, 3.3, 3.8, 4.2, 4.8], lambda a: a, -0.8, 4.1, extrap_low=False)
    pwl("globulin", [2.0, 2.5, 3.0, 3.5, 4.5], lambda a: a, 0.25, 3.0, extrap_low=False)
    pwl("total_bilirubin", [0.2, 0.5, 1.0, 2.0, 4.0], ln, 0.25, 0.5, extrap_low=False)

    # --- metabolic / steatosis drivers ---
    pwl("BMI", [18, 22, 26, 30, 35, 40, 50, 60], lambda b: b, 0.07, 29.0, extrap_low=False)
    pwl("waist_circumference", [70, 85, 95, 105, 115, 130, 150], lambda w: w, 0.035, 100.0,
        extrap_low=False)
    w_lin[idx["told_diabetes"]] += 0.75
    const[0] -= 0.75 * 0.12
    w_lin[idx["told_borderline_diabetes"]] += 0.3
    const[0] -= 0.3 * 0.03
    pwl("HbA1c", [5.0, 5.5, 6.0, 6.5, 7.5, 9.0, 10.5], lambda a: a, 0.28, 5.6, extrap_low=False)
    pwl("triglycerides", [50, 80, 120, 180, 300, 500], ln, 0.2, 110.0, extrap_low=False)
    lin("uric_acid", 0.05, 5.4)

    # --- other: demographics, congestion / systemic disease ---
    lin("age", 0.012, 48.0)
    lin("male", 0.3, 0.5)
    pwl("RDW", [11.5, 12.5, 13.5, 15.0, 17.0, 20.0], lambda r: r, 0.12, 13.4, extrap_low=False)
    pwl("creatinine", [0.6, 1.0, 1.5, 3.0, 6.0], lambda c: c, 0.2, 0.9, extrap_low=False)

    base_logodds = -2.3
    H = len(hid_rows)
    assert 1 <= H <= 64, H

    W0 = np.zeros((2, D)); W0[pos] = w_lin
    b = np.zeros(2); b[pos] = base_logodds + const[0]
    W1 = np.array(hid_rows)
    b1 = np.array(hid_b, float)
    W2 = np.zeros((2, H)); W2[pos] = np.array(hid_out)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
