"""Hand-written model of neonatal death (0-27 days) from facts known at delivery.

score = logits[1] - logits[0] is meant as an approximate log-odds of neonatal death.
logits[0] is identically 0; everything is put into logits[1].

Structure (all constants set by hand from perinatal epidemiology, nothing fitted):
  * a piecewise-linear function of gestational age (hinges at integer weeks),
  * a piecewise-linear function of birth weight (hinges at gram knots),
  * a term-only "small for gestational age" penalty, built from per-week gated
    ReLU pairs (gestational age is recorded in completed weeks, i.e. integers),
  * interactions at the limit of viability (steroids / cesarean / maternal transfer
    mark active obstetric and neonatal management; induction marks comfort care /
    termination for anomalies),
  * small linear and hinge terms for the mother, the pregnancy and the delivery.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Marginal log-odds of neonatal death by gestational age (US live births, approx.)
GA_LOGIT = {
    19: 4.0, 20: 3.0, 21: 2.3, 22: 1.2, 23: -0.1, 24: -1.1, 25: -1.8, 26: -2.3,
    27: -2.7, 28: -3.05, 30: -3.65, 32: -4.3, 34: -4.95, 35: -5.3, 36: -5.65,
    37: -6.1, 38: -6.6, 39: -7.0, 40: -7.1, 41: -7.05, 42: -6.9, 43: -6.75, 44: -6.6,
}
# Marginal log-odds of neonatal death by birth weight (grams)
BW_LOGIT = {
    300: 4.0, 400: 2.5, 500: 1.0, 600: -0.3, 800: -1.6, 1000: -2.4, 1500: -3.6,
    2000: -4.4, 2500: -5.6, 3000: -6.6, 3500: -7.1, 4000: -7.2, 4500: -7.0, 5000: -6.5,
}
GA_SHARE = 0.75   # share of the marginal GA curve kept when BW is also in the model
BW_SHARE = 0.40# share of the marginal BW curve kept when GA is also in the model

# Term / late-preterm SGA: threshold (about the 10th percentile, sexes combined)
SGA_T = {33: 1650, 34: 1850, 35: 2100, 36: 2350, 37: 2550, 38: 2750, 39: 2900, 40: 3000,
         41: 3050, 42: 3050}
SGA_C = 0.0020   # extra log-odds per gram below the threshold
SGA_K = 3000.0    # clamp of the deficit (never binds in practice)
BIG_M = 20000.0   # gate strength
COV_SCALE = 0.85 # overall strength of the non-GA/BW covariate terms

LINEAR = {
    'mother_born_outside_us': -0.10,
    'mother_education': -0.04,
    'mother_non_hispanic_black': 0.05,
    'mother_non_hispanic_american_indian_alaska_native': 0.30,
    'mother_non_hispanic_asian': -0.05,
    'mother_non_hispanic_pacific_islander': 0.20,
    'mother_non_hispanic_multiple_races': 0.10,
    'previous_other_pregnancy_outcomes': 0.08,
    'no_prenatal_care': 0.50,
    'prenatal_care_start_month': 0.03,
    'wic': -0.15,
    'cigarettes_first_trimester': 0.005,
    'cigarettes_third_trimester': 0.008,
    'prepregnancy_diabetes': 0.50,
    'gestational_diabetes': -0.20,
    'prepregnancy_hypertension': 0.10,
    'gestational_hypertension': -0.30,
    'eclampsia': 0.10,
    'previous_preterm_birth': -0.10,
    'infertility_treatment': -0.10,
    'previous_cesarean': -0.10,
    'syphilis': 0.30,
    'chlamydia': -0.05,
    'hepatitis_c': 0.10,
    'external_cephalic_version_successful': -0.20,
    'labor_induced': -0.25,
    'labor_augmented': -0.30,
    'steroids_for_fetal_lung_maturation': -0.40,
    'antibiotics_during_labor': -0.15,
    'chorioamnionitis': 0.20,
    'epidural_or_spinal_anesthesia': -0.40,
    'presentation_breech': 0.30,
    'presentation_other': 0.40,
    'delivery_forceps': 0.30,
    'delivery_vacuum': 0.10,
    'delivery_cesarean': 0.30,
    'attendant_certified_nurse_midwife': -0.30,
    'attendant_other': 0.60,
    'mother_transferred_in': 0.60,
    'payment_medicaid': 0.10,
    'payment_self_pay': 0.30,
    'payment_other': 0.10,
    'birthplace_home_intended': 0.20,
    'birthplace_home_not_intended': 1.00,
    'birthplace_home_intent_not_known': 1.00,
    'birthplace_clinic_or_doctors_office': 0.50,
    'birthplace_other': 0.80,
    'plurality': 0.10,
    'set_order': 0.10,
    'male': 0.20,
}


def _hinge_rep(points):
    """Exact piecewise-linear interpolation of {x: y} as
    y0 + s0*(x - x0) + sum_k d_k * relu(x - x_k) over the interior knots."""
    xs = sorted(points)
    ys = [points[x] for x in xs]
    slopes = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    knots = [(xs[i], slopes[i] - slopes[i - 1]) for i in range(1, len(slopes))]
    return xs[0], ys[0], slopes[0], knots


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    rows, biases, outs = [], [], []

    def unit(coefs, bias, out):
        r = np.zeros(n)
        for name, v in coefs.items():
            r[idx[name]] += v
        rows.append(r)
        biases.append(bias)
        outs.append(out)

    GA, BW = 'gestational_age_weeks', 'birth_weight_grams'

    # --- SGA pairs (term / late preterm), each week gated exactly -------------
    # A_w - B_w = clamp(T_w - BW, 0, K) if GA == w; K if GA < w; 0 if GA > w.
    for w, T in SGA_T.items():
        unit({BW: -1.0, GA: -BIG_M}, T + BIG_M * w, SGA_C)
        unit({BW: -1.0, GA: -BIG_M}, T + BIG_M * w - SGA_K, -SGA_C)
    weeks = sorted(SGA_T)

    def comp(g):  # constant the SGA pairs add at GA == g (< w), to be removed
        return SGA_K * SGA_C * sum(1 for w in weeks if w > g)

    # --- gestational age curve -------------------------------------------------
    ga_pts = {g: GA_SHARE * v for g, v in GA_LOGIT.items()}
    # make sure every integer week in the SGA range (and one below) is a knot
    full = {}
    gs = sorted(ga_pts)
    for g in range(gs[0], gs[-1] + 1):
        if g in ga_pts:
            full[g] = ga_pts[g]
        elif weeks[0] - 1 <= g <= weeks[-1] + 1:
            lo = max(k for k in gs if k < g)
            hi = min(k for k in gs if k > g)
            full[g] = ga_pts[lo] + (ga_pts[hi] - ga_pts[lo]) * (g - lo) / (hi - lo)
    pts = {g: v - comp(g) for g, v in full.items()}
    x0, y0, s0, knots = _hinge_rep(pts)
    W0[1, idx[GA]] += s0
    b[1] += y0 - s0 * x0
    for k, d in knots:
        if abs(d) > 1e-12:
            unit({GA: 1.0}, -float(k), d)

    # --- birth weight curve ----------------------------------------------------
    bw_pts = {g: BW_SHARE * v for g, v in BW_LOGIT.items()}
    x0, y0, s0, knots = _hinge_rep(bw_pts)
    W0[1, idx[BW]] += s0
    b[1] += y0 - s0 * x0
    for k, d in knots:
        if abs(d) > 1e-12:
            unit({BW: 1.0}, -float(k), d)

    # --- limit-of-viability interactions -------------------------------------
    G = 40.0  # gate for binary inputs
    st, cs = 'steroids_for_fetal_lung_maturation', 'delivery_cesarean'
    # steroids: -0.6 log-odds per week below 26, flat below 22
    unit({st: G, GA: -1.0}, 26.0 - G, -0.6)
    unit({st: G, GA: -1.0}, 22.0 - G, 0.6)
    # cesarean: -0.3 per week below 26, flat below 22
    unit({cs: G, GA: -1.0}, 26.0 - G, -0.3)
    unit({cs: G, GA: -1.0}, 22.0 - G, 0.3)
    # induction before 25 weeks: comfort care / termination for anomalies
    unit({'labor_induced': G, GA: -1.0}, 25.0 - G, 0.4)
    # maternal transfer before 26 weeks: to a centre for active care
    unit({'mother_transferred_in': G, GA: -1.0}, 26.0 - G, -0.25)

    # --- covariate hinges --------------------------------------------------------
    S = COV_SCALE
    unit({'mother_age_years': -1.0}, 19.0, S * 0.05)       # young mother
    unit({'mother_age_years': 1.0}, -35.0, S * 0.04)       # older mother
    unit({'prepregnancy_bmi': 1.0}, -30.0, S * 0.02)       # obesity
    unit({'prepregnancy_bmi': -1.0}, 18.5, S * 0.03)       # underweight
    unit({'prenatal_visits': -1.0}, 6.0, S * 0.05)         # few visits
    unit({'live_birth_order': 1.0}, -4.0, S * 0.10)        # high parity
    unit({'months_since_last_live_birth': -1.0}, 12.0, S * 0.02)  # short interval / plural
    unit({'weight_gain_pounds': -1.0}, 10.0, S * 0.02)     # little weight gain

    for name, v in LINEAR.items():
        W0[1, idx[name]] += S * v

    H = len(rows)
    assert H <= 64, H
    W1 = np.array(rows)
    b1 = np.array(biases, dtype=float)
    W2 = np.zeros((2, H))
    W2[1] = outs
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
