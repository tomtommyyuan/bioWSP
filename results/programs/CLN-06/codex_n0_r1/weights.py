"""Hand-specified neonatal mortality ranking model; no fitted parameters.

All coefficients are fixed epidemiologic judgments.  The score resembles a
log odds, but neither its intercept nor its probabilities are calibrated.
"""

import numpy as np


def build(features, classes):
    """Return a linear skip connection and one layer of ReLU hinge terms."""
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 78 or len(idx) != 78:
        raise ValueError("Expected 78 distinct birth-certificate features")
    if len(classes) != 2 or set(classes) != {
        "no_neonatal_death", "neonatal_death"
    }:
        raise ValueError("Unexpected outcome classes")

    death = classes.index("neonatal_death")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[death] = -7.25
    rows, offsets, effects = [], [], []

    def linear(name, coefficient, center=0.0):
        W0[death, idx[name]] += coefficient
        b[death] -= coefficient * center

    def hinge(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(float(offset))
        effects.append(float(coefficient))

    def below(name, knot, coefficient):
        hinge({name: -1.0}, knot, coefficient)

    def above(name, knot, coefficient):
        hinge({name: 1.0}, -knot, coefficient)

    def gestation_modifier(binary_name, upper, lower, coefficient, active=1):
        # Exactly binary * clip(upper - gestation, 0, upper - lower)
        # on the documented input domain.  With the indicator off, the
        # 64-week displacement puts both hinges below zero.
        terms = {"gestational_age_weeks": -1.0}
        if active:
            terms[binary_name] = 64.0
            displacement = -64.0
        else:
            terms[binary_name] = -64.0
            displacement = 0.0
        hinge(terms, upper + displacement, coefficient)
        hinge(terms, lower + displacement, -coefficient)

    # Maturity and absolute mass share the large prematurity signal.  These
    # are joint contributions, not two added univariate mortality curves.
    # The negative change in slope at 37 weeks keeps the term gradient
    # distinct from the moderate-preterm gradient while remaining monotone.
    for knot, coefficient in (
        (39.0, 0.175),
        (37.0, -0.025),
        (34.0, 0.090),
        (32.0, 0.010),
        (28.0, 0.090),
        (25.0, 0.185),
        (23.0, 0.275),
        (19.0, -0.800),
    ):
        below("gestational_age_weeks", knot, coefficient)
    above("gestational_age_weeks", 40.0, 0.15)
    above("gestational_age_weeks", 42.0, 0.10)
    above("gestational_age_weeks", 45.0, -0.25)

    # Smooth changes in slope avoid treating a gram on either side of a
    # clinical weight category as a discontinuous change in prognosis.
    for knot, coefficient in (
        (3500.0, 0.0004875),
        (3000.0, 0.0004875),
        (2000.0, 0.0002250),
        (1250.0, 0.0009000),
        (750.0, 0.0011250),
        (500.0, 0.0022500),
        (250.0, -0.0054750),
    ):
        below("birth_weight_grams", knot, coefficient)
    above("birth_weight_grams", 4000.0, 0.00030)
    above("birth_weight_grams", 4500.0, 0.00035)
    above("birth_weight_grams", 5500.0, -0.00065)

    # Approximate lower growth envelopes, not fitted percentile charts.
    # Their thresholds at 39 weeks are 2830 g and 1945 g.  A small term
    # infant thus receives more concern than the same mass at an earlier
    # gestation; absolute mass still handles very small preterm infants.
    hinge(
        {"gestational_age_weeks": 170.0, "birth_weight_grams": -1.0},
        -3800.0, 0.0014,
    )
    hinge(
        {"gestational_age_weeks": 155.0, "birth_weight_grams": -1.0},
        -4100.0, 0.0018,
    )

    # Care opportunity depends on how long the pregnancy lasted and when
    # care began.  Extra visits beyond this rough expectation earn no
    # further protection; they can themselves reflect a high-risk pregnancy.
    visit_deficit = {
        "gestational_age_weeks": 0.55,
        "prenatal_care_start_month": -0.65,
        "prenatal_visits": -1.0,
    }
    hinge(visit_deficit, -9.0, 0.07)
    hinge(visit_deficit, -17.0, -0.07)
    linear("no_prenatal_care", 0.60)
    above("prenatal_care_start_month", 3.0, 0.04)
    above("prenatal_care_start_month", 8.0, -0.04)

    # Small residual maternal effects after accounting for maturity and size.
    below("mother_age_years", 18.0, 0.03)
    above("mother_age_years", 35.0, 0.02)
    above("mother_age_years", 45.0, -0.02)
    below("prepregnancy_bmi", 18.5, 0.025)
    below("prepregnancy_bmi", 14.0, -0.025)
    above("prepregnancy_bmi", 30.0, 0.014)
    above("prepregnancy_bmi", 40.0, 0.006)
    above("prepregnancy_bmi", 55.0, -0.020)
    below("live_birth_order", 2.0, 0.07)
    above("live_birth_order", 4.0, 0.035)
    linear("previous_other_pregnancy_outcomes", 0.035)
    above("previous_other_pregnancy_outcomes", 3.0, -0.035)

    # Months are birth-to-birth, not the conception interval.  In multiples,
    # the code 3 can mean an earlier infant in this very delivery.  Moving
    # the short-interval hinge to <=3 for multiples removes that artifact.
    hinge(
        {"months_since_last_live_birth": -1.0, "plurality": -15.0},
        33.0, 0.014,
    )

    # Avoid counting correlated trimester reports as independent exposures.
    # Third-trimester smoking is deliberately unused: it is filled with zero
    # for every pregnancy ending before 27 weeks.
    linear("cigarettes_first_trimester", 0.010)
    linear("cigarettes_second_trimester", 0.005)
    hinge(
        {"cigarettes_first_trimester": 1.0,
         "cigarettes_second_trimester": 0.5},
        -30.0, -0.010,
    )

    for name, coefficient in {
        "prepregnancy_diabetes": 0.55,
        "gestational_diabetes": -0.06,
        "prepregnancy_hypertension": 0.12,
        "gestational_hypertension": -0.08,
        "eclampsia": 0.35,
        "previous_preterm_birth": 0.05,
        "infertility_treatment": 0.06,
        "assisted_reproductive_technology": 0.08,
        "previous_cesarean": 0.03,
        "gonorrhea": 0.08,
        "syphilis": 0.60,
        "chlamydia": 0.04,
        "hepatitis_c": 0.12,
        "external_cephalic_version_failed": 0.08,
    }.items():
        linear(name, coefficient)

    # Predictive context, with strong shrinkage because most marginal
    # disparities are already represented by maturity, growth, and care.
    # These are not biological or causal interpretations of social groups.
    linear("mother_education", -0.035, center=4.0)
    for name, coefficient in {
        "mother_born_outside_us": -0.06,
        "mother_non_hispanic_black": 0.05,
        "mother_non_hispanic_american_indian_alaska_native": 0.10,
        "mother_non_hispanic_asian": -0.03,
        "mother_non_hispanic_pacific_islander": 0.10,
        "mother_non_hispanic_multiple_races": 0.02,
        "mother_hispanic": -0.03,
        "wic": -0.03,
        "payment_medicaid": 0.06,
        "payment_self_pay": 0.20,
        "payment_other": 0.03,
    }.items():
        linear(name, coefficient)

    # Delivery variables describe both clinical severity and the context of
    # care.  Their associations conditional on gestation are not treatment
    # effects; in particular, very early vaginal births include precipitous
    # delivery and births for which active neonatal treatment is not planned.
    for name, coefficient in {
        "labor_induced": -0.15,
        "labor_augmented": -0.08,
        "steroids_for_fetal_lung_maturation": 0.20,
        "antibiotics_during_labor": -0.04,
        "chorioamnionitis": 0.35,
        "epidural_or_spinal_anesthesia": -0.32,
        "presentation_breech": 0.40,
        "presentation_other": 0.60,
        "delivery_forceps": 0.10,
        "delivery_vacuum": 0.08,
        "delivery_cesarean": 0.25,
        "cesarean_after_trial_of_labor": 0.16,
        "attendant_certified_nurse_midwife": -0.18,
        "attendant_other_midwife": -0.04,
        "attendant_other": 0.40,
        "mother_transferred_in": 0.55,
        "birthplace_freestanding_birth_center": -0.08,
        "birthplace_home_intended": 0.30,
        "birthplace_home_not_intended": 0.80,
        "birthplace_home_intent_not_known": 0.55,
        "birthplace_clinic_or_doctors_office": 0.50,
        "birthplace_other": 0.65,
        "male": 0.16,
    }.items():
        linear(name, coefficient)
    linear("plurality", 0.05, center=1.0)
    linear("set_order", 0.035, center=1.0)

    gestation_modifier("steroids_for_fetal_lung_maturation", 36, 26, -0.070)
    gestation_modifier("delivery_cesarean", 34, 24, -0.085)
    gestation_modifier("epidural_or_spinal_anesthesia", 32, 24, -0.025)
    gestation_modifier("chorioamnionitis", 36, 28, -0.025)
    gestation_modifier("male", 34, 26, 0.018)
    gestation_modifier("birthplace_hospital", 35, 25, 0.100, active=0)

    # On one-hot/binary inputs these are exact conjunctions.
    hinge({"presentation_breech": 1.0, "delivery_cesarean": -1.0}, 0, 0.65)
    hinge({"presentation_other": 1.0, "delivery_cesarean": -1.0}, 0, 0.40)
    hinge(
        {"delivery_cesarean": 1.0, "epidural_or_spinal_anesthesia": -1.0},
        0, 0.50,
    )

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden-layer budget exceeded")
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[death, :] = effects
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
