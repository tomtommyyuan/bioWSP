"""Hand-specified neonatal mortality ranking model; no estimated parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("neonatal_death")
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = 0.10
    hidden, biases, output = [], [], []

    def add(name, value, center=0.0):
        nonlocal intercept
        linear[idx[name]] += value
        intercept -= value * center

    def hinge(terms, bias, value):
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden.append(row)
        biases.append(bias)
        output.append(value)

    def curve(name, points, scale):
        # Continuous linear interpolation of expert-chosen points, flat outside.
        nonlocal intercept
        if scale == 0.0:
            return
        intercept += scale * points[0][1]
        last_slope = 0.0
        for k, (location, value) in enumerate(points):
            slope = 0.0 if k == len(points) - 1 else (
                (points[k + 1][1] - value) / (points[k + 1][0] - location)
            )
            if abs(slope - last_slope) > 1e-12:
                hinge({name: 1.0}, -location, scale * (slope - last_slope))
            last_slope = slope

    def preterm_effect(flag, start, end, value):
        # Flag-gated ramp, saturated below 'end'; 64 exceeds the gestation range.
        terms = {"gestational_age_weeks": -1.0, flag: 64.0}
        hinge(terms, start - 64.0, value / (start - end))
        hinge(terms, end - 64.0, -value / (start - end))

    curve("gestational_age_weeks", [
        (20, 4.0), (21, 3.0), (22, 1.2), (23, 0.0), (24, -1.0),
        (25, -1.75), (26, -2.3), (28, -3.35), (30, -4.15),
        (32, -4.9), (34, -5.55), (36, -6.15), (37, -6.55),
        (39, -7.25), (40, -7.25), (42, -6.8), (47, -6.3),
    ], 1.00)
    # Approximate small-for-gestation deficit; not an external growth standard.
    hinge({"gestational_age_weeks": 145.0, "birth_weight_grams": -1.0},
          -2700.0, 0.0022)
    # Very severe growth restriction has a steeper risk gradient.
    hinge({"gestational_age_weeks": 75.0, "birth_weight_grams": -1.0},
          -1200.0, 0.0030)
    # Downweight very implausible early gestation paired with a large infant.
    hinge({"birth_weight_grams": 0.001, "gestational_age_weeks": -0.30},
          5.8, -0.70)

    # Independent viability penalties and modest extreme macrosomia risk.
    hinge({"birth_weight_grams": -1.0}, 750.0, 0.0020)
    hinge({"birth_weight_grams": -1.0}, 500.0, 0.0040)
    hinge({"birth_weight_grams": 1.0}, -4500.0, 0.0004)

    add("male", 0.22)
    preterm_effect("male", 32, 24, 0.16)
    add("plurality", -0.10, 1)
    add("set_order", 0.10, 1)

    # Small residual maternal/social associations after accounting for maturity.
    add("mother_born_outside_us", -0.10)
    add("mother_education", -0.060, 4)
    for name, value in {
        "mother_non_hispanic_black": 0.20,
        "mother_non_hispanic_american_indian_alaska_native": 0.12,
        "mother_non_hispanic_asian": -0.15,
        "mother_non_hispanic_pacific_islander": 0.10,
        "mother_non_hispanic_multiple_races": 0.05,
        "mother_hispanic": 0.0,
        "payment_medicaid": 0.15,
        "payment_self_pay": 0.30,
        "payment_other": 0.10,
        "wic": -0.05,
    }.items():
        add(name, value)
    hinge({"mother_age_years": -1}, 20, 0.02)
    hinge({"mother_age_years": 1}, -35, 0.035)
    hinge({"prepregnancy_bmi": -1}, 18.5, 0.025)
    hinge({"prepregnancy_bmi": 1}, -30, 0.015)
    hinge({"prepregnancy_bmi": 1}, -50, -0.015)
    add("previous_other_pregnancy_outcomes", 0.055)
    hinge({"previous_other_pregnancy_outcomes": 1}, -4, -0.055)
    hinge({"live_birth_order": -1}, 2, 0.10)
    hinge({"live_birth_order": 1}, -4, 0.08)
    hinge({"months_since_last_live_birth": -1, "plurality": -20}, 38, 0.008)
    hinge({"months_since_last_live_birth": 1}, -84, 0.0015)
    hinge({"months_since_last_live_birth": 1}, -180, -0.0015)

    add("no_prenatal_care", 0.65)
    add("prenatal_care_start_month", 0.02, 3)
    care = {"gestational_age_weeks": 0.45, "prenatal_visits": -1}
    hinge(care, -6.5, 0.06)
    hinge(care, -16.5, -0.06)
    add("cigarettes_first_trimester", 0.008)
    add("cigarettes_second_trimester", 0.008)
    hinge({"cigarettes_first_trimester": 1, "cigarettes_second_trimester": 1},
          -20, -0.008)
    hinge({"gestational_age_weeks": 1.2, "weight_gain_pounds": -1}, -22, 0.006)

    for name, value in {
        "prepregnancy_diabetes": 0.45,
        "gestational_diabetes": -0.08,
        "prepregnancy_hypertension": 0.05,
        "gestational_hypertension": -0.15,
        "eclampsia": 0.40,
        "previous_preterm_birth": 0.08,
        "infertility_treatment": 0.10,
        "assisted_reproductive_technology": 0.05,
        "previous_cesarean": -0.12,
        "gonorrhea": 0.12,
        "syphilis": 0.50,
        "chlamydia": 0.06,
        "hepatitis_b": 0.02,
        "hepatitis_c": 0.12,
        "labor_induced": -0.30,
        "labor_augmented": -0.20,
        "steroids_for_fetal_lung_maturation": 0.15,
        "antibiotics_during_labor": -0.10,
        "chorioamnionitis": 0.50,
        "epidural_or_spinal_anesthesia": -0.25,
        "presentation_breech": 0.60,
        "presentation_other": 0.55,
        "delivery_forceps": 0.20,
        "delivery_vacuum": 0.10,
        "delivery_cesarean": 0.25,
        "cesarean_after_trial_of_labor": 0.15,
        "attendant_certified_nurse_midwife": -0.35,
        "attendant_other_midwife": 0.10,
        "attendant_other": 0.50,
        "mother_transferred_in": 0.60,
        "birthplace_freestanding_birth_center": 0.15,
        "birthplace_home_intended": 0.45,
        "birthplace_home_not_intended": 0.80,
        "birthplace_home_intent_not_known": 0.70,
        "birthplace_clinic_or_doctors_office": 0.50,
        "birthplace_other": 0.65,
    }.items():
        add(name, value)
    preterm_effect("steroids_for_fetal_lung_maturation", 36, 28, -0.70)
    preterm_effect("delivery_cesarean", 32, 26, -1.05)
    hinge({"presentation_breech": 1, "delivery_spontaneous_vaginal": 1}, -1, 0.65)

    preterm_effect("mother_non_hispanic_black", 34, 26, -0.35)

    h = len(hidden)
    assert 1 <= h <= 64
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w2 = np.zeros((len(classes), h), dtype=np.float64)
    w0[death] = linear
    b[death] = intercept
    w2[death] = output
    return {"W0": w0, "b": b, "W1": np.array(hidden),
            "b1": np.array(biases), "W2": w2}
