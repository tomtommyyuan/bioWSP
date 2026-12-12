"""Hand-set model of neonatal death (death at 0-27 days) from facts known at delivery.

All weights are written by hand from perinatal epidemiology; nothing is fitted.

Structure (all of it goes into logits[1]; logits[0] is identically 0, so score = logits[1]):
  score = f(gestational age) + g(birth weight)           piecewise-linear, built from ReLU hinges
        + corrections for implausible GA/BW combinations
        + interactions of markers of active perinatal care with periviable gestation
        + small main effects of maternal, pregnancy, labour and delivery facts
f and g are on the log-odds scale; their sum approximates the log-odds of neonatal death for
an infant of the given gestation and weight (about 75% at 22 weeks/500 g, 13% at 25 weeks/750 g,
3.5% at 28 weeks/1100 g, 1.3% at 32 weeks/1800 g, 0.35% at 36 weeks/2750 g, 0.08% at 39 weeks/3350 g).
"""
import numpy as np


# f(GA): log-odds contribution of completed weeks of gestation (obstetric estimate),
# for an infant of the weight typical of that gestation once g(BW) is added.
GA_KNOTS = [
    (18.0, -0.5),
    (20.0, -1.5),
    (22.0, -3.2),
    (23.0, -4.15),
    (24.0, -4.9),
    (25.0, -5.2),
    (26.0, -5.4),
    (27.0, -5.6),
    (28.0, -5.8),
    (32.0, -5.95),
    (34.0, -6.1),
    (36.0, -6.2),
    (37.0, -6.4),
    (38.0, -6.8),
    (39.0, -7.1),
    (40.0, -7.25),
    (41.0, -7.15),
    (42.0, -6.85),
    (44.0, -6.6),
]
GA_SLOPE_LEFT = -0.5     # per week below 18 weeks (risk keeps rising)
GA_SLOPE_RIGHT = 0.0     # flat beyond 44 weeks (mostly recording errors)

# g(BW): log-odds contribution of birth weight (grams); 0 at 3300-4000 g.
# Slopes per 100 g: 0.40 below 750 g, 0.20 at 750-1000, 0.16 at 1000-1500,
# 0.12 at 1500-2500, 0.096 at 2500-3300, 0 at 3300-4000, rising again for macrosomia.
BW_KNOTS = [
    (250.0, 4.97),
    (500.0, 4.27),
    (750.0, 3.27),
    (1000.0, 2.77),
    (1500.0, 1.97),
    (2500.0, 0.77),
    (3300.0, 0.0),
    (4000.0, 0.0),
    (4500.0, 0.2),
    (5500.0, 0.45),
]
BW_SLOPE_LEFT = -0.0028   # per gram below 250 g
BW_SLOPE_RIGHT = 0.0      # flat beyond 5500 g


def _hinge_rep(knots, slope_left, slope_right):
    """Represent a piecewise-linear function by  c + a*x + sum_k w_k relu(x - t_k)."""
    xs = [k[0] for k in knots]
    ys = [k[1] for k in knots]
    slopes = [slope_left]
    for i in range(len(xs) - 1):
        slopes.append((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
    slopes.append(slope_right)
    a = slopes[0]
    c = ys[0] - a * xs[0]
    hinges = []
    for i, t in enumerate(xs):
        dw = slopes[i + 1] - slopes[i]
        if abs(dw) > 1e-12:
            hinges.append((t, dw))
    return c, a, hinges


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n_in = len(features)
    pos = classes.index("neonatal_death")

    w_lin = np.zeros(n_in)       # direct linear part of the score
    bias = 0.0
    units = []                   # (input weight vector, input bias, output weight)

    def unit(coefs, b1, w_out):
        v = np.zeros(n_in)
        for name, c in coefs.items():
            v[idx[name]] += c
        units.append((v, float(b1), float(w_out)))

    def lin(name, w):
        w_lin[idx[name]] += w

    GA = "gestational_age_weeks"
    BW = "birth_weight_grams"

    # ---- f(GA) and g(BW) -------------------------------------------------------------
    c, a, hinges = _hinge_rep(GA_KNOTS, GA_SLOPE_LEFT, GA_SLOPE_RIGHT)
    bias += c
    lin(GA, a)
    for t, dw in hinges:
        unit({GA: 1.0}, -t, dw)              # relu(GA - t)

    c, a, hinges = _hinge_rep(BW_KNOTS, BW_SLOPE_LEFT, BW_SLOPE_RIGHT)
    bias += c
    lin(BW, a)
    for t, dw in hinges:
        unit({BW: 1.0}, -t, dw)              # relu(BW - t)

    # ---- implausible combination: weight far above any plausible for the stated gestation
    # (gestation most likely misrecorded; the weight is the more reliable of the two).
    # relu(BW - 220*GA + 3640) is 0 unless BW exceeds ~700 g + 220 g/week above 22 weeks + 500 g.
    unit({BW: 1.0, GA: -220.0}, 3640.0, -0.0015)

    # ---- periviable gestation x markers of active obstetric/neonatal care -------------
    # relu(S*x - S + (A - GA)) equals max(0, A - GA) when x == 1 and 0 when x == 0.
    S = 40.0
    def gated(name, A, w_per_week):
        unit({name: S, GA: -1.0}, A - S, w_per_week)

    gated("steroids_for_fetal_lung_maturation", 30.0, -0.15)  # active care: -1.2 at 22 wk
    gated("delivery_cesarean", 27.0, -0.20)                   # active care at 22-26 wk
    gated("mother_transferred_in", 28.0, -0.08)               # transferred to a tertiary centre
    gated("labor_induced", 26.0, +0.20)                       # previable induction/termination

    # ---- prenatal visits below what is expected for the length of the pregnancy -------
    # expected ~0.4 visits per week after 8 weeks; deficit beyond 2 visits adds risk.
    unit({GA: 0.4, "prenatal_visits": -1.0}, -3.2 - 2.0, 0.05)

    # ---- short interval since the last live birth (not the plural-delivery code) ------
    # relu(18 - months - 20*(set_order - 1)): zero for later-born infants of a plural delivery.
    unit({"months_since_last_live_birth": -1.0, "set_order": -20.0}, 18.0 + 20.0, 0.025)

    # ---- maternal age (U-shape) --------------------------------------------------------
    unit({"mother_age_years": -1.0}, 20.0, 0.04)    # teenage mothers
    unit({"mother_age_years": 1.0}, -35.0, 0.03)    # older mothers

    # ---- smoking, capped at 20 per day ------------------------------------------------
    lin("cigarettes_first_trimester", 0.012)
    unit({"cigarettes_first_trimester": 1.0}, -20.0, -0.012)

    # ---- obesity --------------------------------------------------------------------
    unit({"prepregnancy_bmi": 1.0}, -30.0, 0.02)
    unit({"prepregnancy_bmi": 1.0}, -50.0, -0.02)   # cap

    # ---- earlier losses, capped at 5 -------------------------------------------------
    lin("previous_other_pregnancy_outcomes", 0.05)
    unit({"previous_other_pregnancy_outcomes": 1.0}, -5.0, -0.05)

    # ---- high birth order --------------------------------------------------------------
    unit({"live_birth_order": 1.0}, -4.0, 0.05)

    # ---- main effects (log-odds, given gestation and weight) ----------------------------
    main = {
        "mother_born_outside_us": -0.10,
        "mother_education": -0.04,
        "mother_non_hispanic_black": 0.10,
        "mother_non_hispanic_american_indian_alaska_native": 0.25,
        "mother_non_hispanic_asian": -0.10,
        "mother_non_hispanic_pacific_islander": 0.20,
        "mother_non_hispanic_multiple_races": 0.05,
        "mother_hispanic": -0.05,
        "no_prenatal_care": 0.50,
        "prenatal_care_start_month": 0.03,
        "wic": -0.10,
        "prepregnancy_diabetes": 0.35,
        "gestational_diabetes": -0.10,
        "prepregnancy_hypertension": 0.10,
        "gestational_hypertension": -0.15,
        "eclampsia": 0.20,
        "previous_preterm_birth": -0.05,
        "infertility_treatment": -0.10,
        "assisted_reproductive_technology": -0.05,
        "gonorrhea": 0.10,
        "syphilis": 0.30,
        "hepatitis_c": 0.10,
        "external_cephalic_version_successful": -0.20,
        "labor_induced": -0.25,
        "labor_augmented": -0.15,
        "antibiotics_during_labor": -0.10,
        "chorioamnionitis": 0.30,
        "epidural_or_spinal_anesthesia": -0.20,
        "presentation_breech": 0.15,
        "presentation_other": 0.25,
        "delivery_forceps": 0.10,
        "delivery_vacuum": 0.15,
        "delivery_cesarean": 0.15,
        "cesarean_after_trial_of_labor": 0.15,
        "attendant_certified_nurse_midwife": -0.30,
        "attendant_other_midwife": 0.10,
        "attendant_other": 0.50,
        "mother_transferred_in": 0.25,
        "payment_medicaid": 0.10,
        "payment_self_pay": 0.35,
        "payment_other": 0.05,
        "birthplace_freestanding_birth_center": -0.10,
        "birthplace_home_intended": 0.10,
        "birthplace_home_not_intended": 1.00,
        "birthplace_home_intent_not_known": 0.60,
        "birthplace_clinic_or_doctors_office": 0.50,
        "birthplace_other": 0.70,
        "male": 0.15,
    }
    for name, w in main.items():
        lin(name, w)

    # plurality: at a given weight a twin is less at risk than a singleton (twins are smaller
    # at each gestation); later-born infants of a plural delivery are at higher risk.
    lin("plurality", -0.15)
    bias += 0.15
    lin("set_order", 0.15)
    bias -= 0.15

    # centring of the covariate adjustments (only shifts the threshold, not the ranking)
    bias += 0.3

    H = len(units)
    W1 = np.zeros((H, n_in))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (v, bb, wo) in enumerate(units):
        W1[j] = v
        b1[j] = bb
        W2[pos, j] = wo
    W0 = np.zeros((2, n_in))
    W0[pos] = w_lin
    b = np.zeros(2)
    b[pos] = bias
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
