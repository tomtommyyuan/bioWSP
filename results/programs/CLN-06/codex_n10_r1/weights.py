"""Hand-specified birth-time neonatal mortality score; no fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -7.65
    hidden, offsets, outputs = [], [], []

    def add(name, coefficient):
        linear[idx[name]] += coefficient

    def hinge(terms, offset, coefficient):
        row = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(offset)
        outputs.append(coefficient)

    def curve(name, knots, values):
        # Continuous piecewise-linear curve, constant outside the knot range.
        slopes = np.diff(values) / np.diff(knots)
        nonlocal intercept
        intercept += values[0]
        hinge({name: 1.0}, -knots[0], slopes[0])
        for j in range(1, len(knots) - 1):
            hinge({name: 1.0}, -knots[j], slopes[j] - slopes[j - 1])
        hinge({name: 1.0}, -knots[-1], -slopes[-1])

    def early_effect(name, low, high, coefficient):
        # The binary item's effect ramps up as gestation falls high -> low.
        # 60 exceeds the range of completed gestational weeks.
        scale = coefficient / (high - low)
        hinge({name: 60.0, 'gestational_age_weeks': -1.0}, high - 60.0, scale)
        hinge({name: 60.0, 'gestational_age_weeks': -1.0}, low - 60.0, -scale)

    # Both immaturity and size matter. These are deliberately partial effects:
    # giving each its full marginal mortality gradient would count prematurity twice.
    curve('gestational_age_weeks',
          [17., 20., 22., 23., 24., 26., 28., 32., 34., 37., 39., 41., 44.],
          [9.0, 7.3, 5.6, 4.6, 3.95, 2.95, 2.20, 1.90, 1.55, .85, 0., .08, .55])
    curve('birth_weight_grams',
          [227., 350., 500., 750., 1000., 1500., 2000., 2500., 3000., 3500., 4000., 4500., 6000.],
          [5.4, 4.5, 3.6, 2.9, 2.4, 1.5, .8, .50, .20, 0., 0., .15, .7])

    # A term infant weighing 1800 g has more evidence of growth restriction or
    # an unobserved anomaly than a preterm infant of the same weight. A rough
    # lower growth boundary is 190 g/week, reaching 3 kg around 39 weeks.
    hinge({'gestational_age_weeks': .190, 'birth_weight_grams': -.001}, -4.42, 1.2)
    hinge({'gestational_age_weeks': .190, 'birth_weight_grams': -.001}, -4.92, .5)

    # Small residual demographic effects after accounting for gestation and size.
    # Race/origin coefficients are zero: population mortality disparities are
    # substantially mediated by prematurity, growth, care, and recorded conditions.
    add('male', .18)
    add('mother_born_outside_us', -.08)
    add('mother_education', -.025)
    intercept += .10
    hinge({'mother_age_years': -1.0}, 20., .025)
    hinge({'mother_age_years': 1.0}, -35., .025)
    hinge({'mother_age_years': 1.0}, -40., .015)
    hinge({'live_birth_order': 1.0}, -3., .035)
    curve('previous_other_pregnancy_outcomes', [0., 3., 10.], [0., .12, .19])
    add('plurality', .10)
    add('set_order', .05)
    intercept -= .15

    # Prenatal care is compared with a rough opportunity for visits at this
    # gestation, with fewer expected visits if care began later.
    add('no_prenatal_care', .50)
    hinge({'gestational_age_weeks': .65, 'prenatal_care_start_month': -.5,
           'prenatal_visits': -1.0}, -14., .09)
    hinge({'gestational_age_weeks': .65, 'prenatal_care_start_month': -.5,
           'prenatal_visits': -1.0}, -22., -.09)
    curve('cigarettes_first_trimester', [0., 10., 40.], [0., .08, .14])
    hinge({'prepregnancy_bmi': 1.0}, -30., .008)
    hinge({'prepregnancy_bmi': 1.0}, -50., -.008)

    for name, coefficient in {
        'prepregnancy_diabetes': .45,
        'gestational_diabetes': -.05,
        'prepregnancy_hypertension': .10,
        'gestational_hypertension': -.10,
        'eclampsia': .35,
        'previous_preterm_birth': .05,
        'infertility_treatment': .05,
        'syphilis': .45,
        'gonorrhea': .08,
        'chlamydia': .03,
        'hepatitis_c': .08,
        'labor_induced': -.20,
        'labor_augmented': -.15,
        'steroids_for_fetal_lung_maturation': .15,
        'antibiotics_during_labor': -.08,
        'chorioamnionitis': .35,
        'epidural_or_spinal_anesthesia': -.30,
        'presentation_breech': .55,
        'presentation_other': .85,
        'delivery_forceps': .10,
        'delivery_vacuum': .05,
        'delivery_cesarean': .25,
        'cesarean_after_trial_of_labor': .10,
        'attendant_certified_nurse_midwife': -.20,
        'attendant_other': .40,
        'mother_transferred_in': .80,
        'payment_medicaid': .06,
        'payment_self_pay': .15,
        'birthplace_freestanding_birth_center': .10,
        'birthplace_home_intended': .35,
        'birthplace_home_not_intended': .80,
        'birthplace_home_intent_not_known': .65,
        'birthplace_clinic_or_doctors_office': .60,
        'birthplace_other': .75,
    }.items():
        add(name, coefficient)

    early_effect('steroids_for_fetal_lung_maturation', 27., 34., -.75)
    early_effect('delivery_cesarean', 25., 35., -.75)
    early_effect('labor_induced', 23., 30., 1.0)
    hinge({'presentation_breech': 1., 'delivery_spontaneous_vaginal': 1.}, -1., .60)

    assert len(hidden) <= 64
    death = classes.index('neonatal_death')
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    w0[death] = linear
    b[death] = intercept
    w2[death] = outputs
    return {'W0': w0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': w2}
