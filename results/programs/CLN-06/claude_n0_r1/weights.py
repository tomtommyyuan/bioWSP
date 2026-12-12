"""Hand-set model of neonatal death (death at 0-27 days) from birth-certificate facts.

score = logits[1] - logits[0]; logits[0] is kept at 0, so the score is an approximate log-odds
of neonatal death.  Every number below is a prior from perinatal epidemiology, not fitted.

Structure
- The core is an additive, piecewise-linear log-odds in gestational age (GA) and birth weight (BW),
  built from ReLU hinges in the hidden layer.  Along the typical GA/BW "diagonal" the two parts add up
  to the U.S. neonatal mortality of live births at that maturity (all live births, including those
  given comfort care only); BW carries ~65% of it, GA ~35%, so being small for GA (or GA-misdated)
  raises the risk.
- A few hidden units are interactions with immaturity: no antenatal steroids, a cesarean, an
  induction, each of which matters mostly for very preterm/periviable births (markers of whether the
  infant was actively managed).
- Everything else enters linearly (or through a capped hinge) with small conditional log odds ratios.
"""
import numpy as np


# Neonatal-death log-odds along the typical GA / BW diagonal: (weeks, grams, logit)
DIAGONAL = [
    (17, 200, 5.6),
    (18, 250, 5.0),
    (20, 350, 3.6),
    (21, 420, 2.6),
    (22, 500, 1.2),
    (23, 590, 0.0),
    (24, 670, -0.85),
    (25, 760, -1.5),
    (26, 860, -2.1),
    (27, 980, -2.5),
    (28, 1100, -2.9),
    (30, 1400, -3.7),
    (32, 1750, -4.4),
    (34, 2250, -5.3),
    (36, 2700, -6.0),
    (37, 2950, -6.4),
    (38, 3150, -6.9),
    (39, 3350, -7.35),
    (40, 3500, -7.6),
    (41, 3650, -7.6),
]
BW_SHARE = 0.65
GA_SHARE = 0.35


def _piecewise(xs, ys, left_slope, right_slope):
    """Piecewise-linear f through (xs, ys), extended with the given slopes.

    Returns (intercept, linear slope, [(knot, slope change), ...]) such that
    f(x) = intercept + slope * x + sum_k change_k * relu(x - knot_k)."""
    slopes = [left_slope]
    for i in range(len(xs) - 1):
        slopes.append((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
    slopes.append(right_slope)
    hinges = []
    for j, xk in enumerate(xs):
        d = slopes[j + 1] - slopes[j]
        if abs(d) > 1e-12:
            hinges.append((xk, d))
    intercept = ys[0] - left_slope * xs[0]
    return intercept, left_slope, hinges


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)          # linear part of the score
    bias = 0.0
    W1, b1, W2 = [], [], []  # hidden units: relu(W1 x + b1), output weight W2

    def unit(coefs, const, out):
        row = np.zeros(n)
        for name, c in coefs.items():
            row[idx[name]] += c
        W1.append(row)
        b1.append(const)
        W2.append(out)

    # ---------------- core: gestational age and birth weight ----------------
    gas = [d[0] for d in DIAGONAL]
    bws = [d[1] / 1000.0 for d in DIAGONAL]  # kg inside the hidden layer
    ts = [d[2] for d in DIAGONAL]

    # GA part: beyond 41 weeks a slight rise (post-term)
    c0, m, hinges = _piecewise(gas, [GA_SHARE * t for t in ts],
                               left_slope=GA_SHARE * -0.6, right_slope=0.08)
    bias += c0
    w[idx['gestational_age_weeks']] += m
    for knot, d in hinges:
        unit({'gestational_age_weeks': 1.0}, -knot, d)

    # BW part: flat 3.65-4.0 kg, then a slight rise for macrosomia
    bw_x = bws + [4.0, 4.5]
    bw_y = [BW_SHARE * t for t in ts] + [BW_SHARE * -7.6, BW_SHARE * -7.6 + 0.12]
    c0, m, hinges = _piecewise(bw_x, bw_y, left_slope=BW_SHARE * -12.0, right_slope=0.4)
    bias += c0
    w[idx['birth_weight_grams']] += m / 1000.0
    for knot, d in hinges:
        unit({'birth_weight_grams': 0.001}, -knot, d)

    # ---------------- interactions with immaturity ----------------
    GA = 'gestational_age_weeks'
    # no antenatal steroids: extra risk growing below 32 weeks (no active management)
    unit({GA: -1.0, 'steroids_for_fetal_lung_maturation': -40.0}, 32.0, 0.13)
    # re-centre: most very preterm infants did get steroids
    unit({GA: -1.0}, 32.0, -0.035)
    # cesarean at a periviable / extremely preterm age: intent to save the infant
    unit({GA: -1.0, 'delivery_cesarean': 40.0}, 28.0 - 40.0, -0.12)
    # induction before viability: often a pregnancy ended for maternal reasons / lethal conditions
    unit({GA: -1.0, 'labor_induced': 40.0}, 25.0 - 40.0, 0.12)

    # ---------------- other facts: conditional log odds ratios ----------------
    def lin(name, v):
        w[idx[name]] += v

    # mother's age: teen and older mothers
    unit({'mother_age_years': -1.0}, 20.0, 0.04)
    unit({'mother_age_years': 1.0}, -35.0, 0.03)
    lin('mother_born_outside_us', -0.10)
    lin('mother_education', -0.05)
    bias += 0.05 * 4
    lin('mother_non_hispanic_black', 0.12)
    lin('mother_non_hispanic_american_indian_alaska_native', 0.25)
    lin('mother_non_hispanic_asian', -0.10)
    lin('mother_non_hispanic_pacific_islander', 0.15)
    lin('mother_non_hispanic_multiple_races', 0.05)
    lin('mother_hispanic', -0.05)

    # reproductive history
    lin('live_birth_order', 0.03)
    lin('previous_other_pregnancy_outcomes', 0.08)
    # short interval since previous live birth (also 3 = plural delivery)
    unit({'months_since_last_live_birth': -1.0}, 15.0, 0.015)

    # prenatal care
    lin('no_prenatal_care', 0.6)
    lin('prenatal_care_start_month', 0.03)
    unit({'prenatal_visits': -1.0}, 8.0, 0.03)
    lin('wic', -0.05)

    # smoking during pregnancy, capped at 10 per day
    unit({'cigarettes_second_trimester': 1.0}, 0.0, 0.015)
    unit({'cigarettes_second_trimester': 1.0}, -10.0, -0.015)

    # body size
    lin('mother_height_inches', -0.01)
    lin('prepregnancy_bmi', 0.015)
    unit({'weight_gain_pounds': -1.0}, 15.0, 0.025)

    # medical risk factors
    lin('prepregnancy_diabetes', 0.45)
    lin('gestational_diabetes', -0.10)
    lin('prepregnancy_hypertension', 0.10)
    lin('gestational_hypertension', -0.25)
    lin('eclampsia', 0.20)
    lin('previous_preterm_birth', 0.05)
    lin('infertility_treatment', -0.05)
    lin('assisted_reproductive_technology', -0.05)
    lin('syphilis', 0.30)
    lin('gonorrhea', 0.10)
    lin('hepatitis_c', 0.10)

    # procedures, labour and delivery
    lin('external_cephalic_version_successful', -0.30)
    lin('external_cephalic_version_failed', -0.10)
    lin('labor_induced', -0.20)
    lin('labor_augmented', -0.15)
    lin('antibiotics_during_labor', -0.10)
    lin('chorioamnionitis', 0.30)
    lin('epidural_or_spinal_anesthesia', -0.30)
    lin('presentation_breech', 0.35)
    lin('presentation_other', 0.40)
    lin('delivery_forceps', 0.20)
    lin('delivery_vacuum', 0.10)
    lin('delivery_cesarean', 0.20)
    lin('cesarean_after_trial_of_labor', 0.10)
    lin('attendant_certified_nurse_midwife', -0.30)
    lin('attendant_other_midwife', -0.10)
    lin('attendant_other', 0.30)
    lin('mother_transferred_in', 0.15)
    lin('payment_medicaid', 0.10)
    lin('payment_self_pay', 0.35)

    # place of birth
    lin('birthplace_freestanding_birth_center', -0.40)
    lin('birthplace_home_intended', 0.20)
    lin('birthplace_home_not_intended', 1.00)
    lin('birthplace_home_intent_not_known', 0.80)
    lin('birthplace_clinic_or_doctors_office', 0.50)
    lin('birthplace_other', 1.00)

    # infant
    lin('set_order', 0.10)
    lin('male', 0.20)

    # re-centre: a typical infant's linear terms (epidural, height, ...) pull it ~0.3 below the diagonal
    bias += 0.3

    W0 = np.zeros((2, n))
    W0[1] = w
    b = np.array([0.0, bias])
    H = len(W2)
    assert 1 <= H <= 64, H
    W1 = np.array(W1)
    b1 = np.array(b1, dtype=float)
    W2m = np.zeros((2, H))
    W2m[1] = np.array(W2)
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2m}
