"""Hand-set model of neonatal death (death at 0-27 days) from facts known at delivery.

score = logit[1] - logit[0]; logit[0] is kept at 0, so the score is an approximate log-odds of neonatal death.

Structure
* Two piecewise-linear curves, built from hinge units relu(knot - x):
    g(GA)  = log-odds of neonatal death by completed weeks of gestation (U.S. linked-file figures, from memory)
    h(BW)  = log-odds of neonatal death by birth weight in grams
  The score uses W_GA * g + W_BW * h, so an infant small for its gestation (or of weight implausibly high for
  a recorded very short gestation) sits between the two curves.
* Gated interaction units relu(M*flag - M + (knot - GA)) that are non-zero only when a flag is set AND the
  gestation is short: at the limit of viability, a cesarean or antenatal steroids mark active (intensive) care
  and much better survival, while an induction marks either a termination or comfort care.
* A few saturating units (mother's age U-shape, cigarettes).
* Linear adjustments for the rest, set as approximate log odds ratios conditional on gestation and weight.
"""
import numpy as np

# Mixing of the two maturity curves (they sum to 1 so the curves stay on the log-odds scale).
W_GA = 0.45
W_BW = 0.55
# Common multiplier of the linear adjustments.
ADJ_SCALE = 1.0

# Log-odds of neonatal death by completed weeks of gestation (all live births).
GA_KNOTS = [
    (17, 3.2), (20, 2.6), (21, 2.0), (22, 0.9), (23, -0.2), (24, -1.2), (25, -1.8), (26, -2.3),
    (27, -2.7), (28, -3.1), (30, -3.8), (32, -4.4), (34, -5.0), (36, -5.7), (37, -6.3), (38, -6.9),
    (39, -7.3), (40, -7.4), (41, -7.3), (42, -7.1), (44, -6.9),
]
# Log-odds of neonatal death by birth weight (grams).
BW_KNOTS = [
    (250, 2.8), (400, 1.8), (500, 0.9), (625, -0.5), (875, -2.2), (1125, -3.2), (1375, -3.7),
    (1750, -4.4), (2250, -5.3), (2750, -6.5), (3250, -7.1), (3750, -7.4), (4250, -7.4), (4750, -7.0),
    (5500, -6.6),
]

# Linear log-odds adjustments (conditional on gestation and weight).
LINEAR = {
    'mother_born_outside_us': -0.10,
    'mother_education': -0.04,
    'mother_non_hispanic_black': 0.05,
    'mother_non_hispanic_american_indian_alaska_native': 0.25,
    'mother_non_hispanic_asian': -0.05,
    'mother_non_hispanic_pacific_islander': 0.15,
    'mother_non_hispanic_multiple_races': 0.05,
    'mother_hispanic': -0.05,
    'live_birth_order': 0.04,
    'previous_other_pregnancy_outcomes': 0.07,
    'no_prenatal_care': 0.50,
    'prenatal_care_start_month': 0.03,
    'prenatal_visits': -0.02,
    'wic': -0.10,
    'prepregnancy_bmi': 0.012,
    'weight_gain_pounds': -0.003,
    'prepregnancy_diabetes': 0.40,
    'gestational_diabetes': -0.15,
    'prepregnancy_hypertension': 0.10,
    'gestational_hypertension': -0.20,
    'eclampsia': 0.20,
    'previous_preterm_birth': 0.0,
    'previous_cesarean': -0.05,
    'syphilis': 0.30,
    'hepatitis_c': 0.10,
    'external_cephalic_version_failed': 0.10,
    'labor_induced': -0.20,
    'labor_augmented': -0.10,
    'steroids_for_fetal_lung_maturation': -0.10,
    'chorioamnionitis': 0.30,
    'epidural_or_spinal_anesthesia': -0.20,
    'presentation_breech': 0.20,
    'presentation_other': 0.30,
    'delivery_forceps': 0.20,
    'delivery_vacuum': 0.10,
    'delivery_cesarean': 0.15,
    'cesarean_after_trial_of_labor': 0.10,
    'attendant_certified_nurse_midwife': -0.10,
    'attendant_other_midwife': 0.20,
    'attendant_other': 0.40,
    'mother_transferred_in': 0.50,
    'payment_medicaid': 0.10,
    'payment_self_pay': 0.30,
    'birthplace_freestanding_birth_center': 0.0,
    'birthplace_home_intended': 0.30,
    'birthplace_home_not_intended': 1.00,
    'birthplace_home_intent_not_known': 0.80,
    'birthplace_clinic_or_doctors_office': 0.50,
    'birthplace_other': 0.60,
    'plurality': -0.10,
    'set_order': 0.10,
    'male': 0.25,
}

# Gated units: (flag, GA knot, log-odds per week below knot when flag set).
GATED = [
    ('delivery_cesarean', 26.0, -0.40),
    ('steroids_for_fetal_lung_maturation', 29.0, -0.20),
    ('labor_induced', 24.0, 0.30),
]
GATE_M = 25.0


def _hinges(knots):
    """Piecewise-linear f through knots as v_last + sum a_k relu(x_k - x); flat outside the knot range."""
    xs = np.array([k[0] for k in knots], float)
    vs = np.array([k[1] for k in knots], float)
    n = len(xs)
    # s[k] = slope of f w.r.t. decreasing x on segment [x_{k-1}, x_k], k = 1..n-1; zero right of the last knot
    s = np.zeros(n + 1)
    for k in range(1, n):
        s[k] = (vs[k - 1] - vs[k]) / (xs[k] - xs[k - 1])
    a = np.zeros(n)
    for k in range(n):
        a[k] = (s[k] if k >= 1 else 0.0) - s[k + 1]
    return xs, a, vs[-1]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index('neonatal_death')

    units = []  # (w1 row, b1, w2 weight for the positive class)
    const = 0.0

    def unit(coefs, bias, out):
        row = np.zeros(D)
        for f, c in coefs.items():
            row[idx[f]] += c
        units.append((row, bias, out))

    for name, knots, wmix in (('gestational_age_weeks', GA_KNOTS, W_GA),
                              ('birth_weight_grams', BW_KNOTS, W_BW)):
        xs, a, v_last = _hinges(knots)
        const += wmix * v_last
        for xk, ak in zip(xs, a):
            if abs(ak) > 1e-12:
                unit({name: -1.0}, xk, wmix * ak)

    for flag, knot, w in GATED:
        unit({flag: GATE_M, 'gestational_age_weeks': -1.0}, knot - GATE_M, w)

    # Mother's age: higher risk for young teens and for women around 40 or older.
    unit({'mother_age_years': -1.0}, 20.0, 0.05)
    unit({'mother_age_years': 1.0}, -38.0, 0.04)
    # Cigarettes in the first trimester, saturating at 20 per day.
    unit({'cigarettes_first_trimester': 1.0}, 0.0, 0.012)
    unit({'cigarettes_first_trimester': 1.0}, -20.0, -0.012)

    H = len(units)
    W1 = np.stack([u[0] for u in units])
    b1 = np.array([u[1] for u in units])
    W2 = np.zeros((2, H))
    W2[pos] = [u[2] for u in units]

    W0 = np.zeros((2, D))
    for f, c in LINEAR.items():
        W0[pos, idx[f]] = c * ADJ_SCALE
    b = np.zeros(2)
    b[pos] = const
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
