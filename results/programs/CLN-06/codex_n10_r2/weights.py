import numpy as np


def build(features, classes):
    """Hand-specified birth-time neonatal mortality score; no fitting or data access.

    The score is on an approximate log-odds scale, but is intended for ranking.
    Each hinge and coefficient below is an explicit epidemiological judgment.
    """
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index('neonatal_death')
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[death] = -7.10
    hidden, intercepts, outputs = [], [], []

    def linear(name, coefficient, center=0.0):
        w0[death, idx[name]] += coefficient
        bias[death] -= coefficient * center

    def hinge(terms, intercept, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        intercepts.append(intercept)
        outputs.append(coefficient)

    def below(name, knot, coefficient):
        hinge({name: -1.0}, knot, coefficient)

    def above(name, knot, coefficient):
        hinge({name: 1.0}, -knot, coefficient)

    def early_with(flag, upper, lower, total):
        # For a binary flag, total * flag * clip((upper - GA)/(upper-lower), 0, 1).
        # The large gate is inactive for flag=0 over the certificate GA range.
        terms = {'gestational_age_weeks': -1.0, flag: 100.0}
        hinge(terms, upper - 100.0, total / (upper - lower))
        hinge(terms, lower - 100.0, -total / (upper - lower))

    # Partial effect of immaturity after accounting for birth weight.
    for knot, change in ((39, .32), (37, -.22), (35, .05), (32, .05), (28, .05),
                         (26, .05), (24, .15), (22, .15)):
        below('gestational_age_weeks', knot, 1.4 * change)
    above('gestational_age_weeks', 41, .20)
    above('gestational_age_weeks', 44, -.20)
    above('gestational_age_weeks', 40, .10)
    above('gestational_age_weeks', 44, -.10)

    # Weight slopes become progressively steeper toward the limits of viability.
    for knot, change in ((3500, .0005), (3000, .0002), (2500, .0003),
                         (2000, .0002), (1500, .0004), (1000, .0014),
                         (750, .0010), (500, .0020)):
        below('birth_weight_grams', knot, .8 * change)
    for knot, change in ((4200, .0002), (5000, .0004), (6000, -.0006)):
        above('birth_weight_grams', knot, change)

    # Approximate lower size-for-gestation envelope, in grams. This adds risk for
    # severe growth restriction without treating an ordinary preterm baby as SGA.
    hinge({'gestational_age_weeks': 170.0, 'birth_weight_grams': -1.0},
          -3800.0, .0012)

    below('mother_age_years', 20, .025)
    above('mother_age_years', 35, .020)
    above('mother_age_years', 40, .025)
    below('prepregnancy_bmi', 18.5, .025)
    above('prepregnancy_bmi', 30, .015)
    above('prepregnancy_bmi', 50, -.015)

    # Visit shortfall is relative to the time available in this pregnancy.
    visit_terms = {'gestational_age_weeks': .5, 'prenatal_visits': -1.0}
    hinge(visit_terms, -9.0, .10)
    hinge(visit_terms, -17.0, -.10)
    above('prenatal_care_start_month', 4, .025)
    above('prenatal_care_start_month', 8, -.025)
    above('cigarettes_first_trimester', 0, .018)
    above('cigarettes_first_trimester', 15, -.018)
    above('previous_other_pregnancy_outcomes', 0, .050)
    above('previous_other_pregnancy_outcomes', 4, -.050)
    below('live_birth_order', 2, .08)
    above('live_birth_order', 4, .05)
    above('plurality', 2, .15)

    # Conditional associations: treatment and delivery choices are also markers
    # of the circumstances of the birth; these are not causal treatment effects.
    early_with('steroids_for_fetal_lung_maturation', 35, 27, -1.00)
    early_with('delivery_cesarean', 32, 24, -1.20)
    early_with('labor_induced', 29, 23, 1.40)
    early_with('mother_non_hispanic_black', 34, 26, -.25)

    effects = {
        'mother_born_outside_us': -.10,
        'mother_non_hispanic_black': .12,
        'mother_non_hispanic_american_indian_alaska_native': .15,
        'mother_non_hispanic_asian': -.05,
        'mother_non_hispanic_pacific_islander': .15,
        'mother_non_hispanic_multiple_races': .05,
        'mother_hispanic': -.06,
        'no_prenatal_care': .80,
        'wic': -.05,
        'prepregnancy_diabetes': .35,
        'gestational_diabetes': -.08,
        'prepregnancy_hypertension': .10,
        'gestational_hypertension': -.15,
        'eclampsia': .25,
        'previous_preterm_birth': -.05,
        'infertility_treatment': .08,
        'assisted_reproductive_technology': .05,
        'previous_cesarean': -.08,
        'gonorrhea': .08,
        'syphilis': .40,
        'chlamydia': .03,
        'hepatitis_b': .02,
        'hepatitis_c': .10,
        'external_cephalic_version_failed': .08,
        'labor_induced': -.12,
        'labor_augmented': -.10,
        'steroids_for_fetal_lung_maturation': .60,
        'antibiotics_during_labor': .03,
        'chorioamnionitis': .40,
        'epidural_or_spinal_anesthesia': -.40,
        'presentation_breech': .90,
        'presentation_other': 1.10,
        'delivery_forceps': .12,
        'delivery_vacuum': .06,
        'delivery_cesarean': .62,
        'cesarean_after_trial_of_labor': .25,
        'attendant_certified_nurse_midwife': -.35,
        'attendant_other_midwife': .10,
        'attendant_other': 1.00,
        'mother_transferred_in': .80,
        'payment_medicaid': .10,
        'payment_self_pay': .35,
        'payment_other': .10,
        'birthplace_freestanding_birth_center': .10,
        'birthplace_home_intended': .45,
        'birthplace_home_not_intended': .70,
        'birthplace_home_intent_not_known': .60,
        'birthplace_clinic_or_doctors_office': .60,
        'birthplace_other': .70,
        'male': .16,
    }
    for name, coefficient in effects.items():
        linear(name, coefficient)
    linear('mother_education', -.035, center=4)
    linear('plurality', -.05, center=1)
    linear('set_order', .04, center=1)

    w1 = np.stack(hidden)
    w2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    w2[death] = np.asarray(outputs, dtype=np.float64)
    assert len(hidden) <= 64
    return {'W0': w0, 'b': bias, 'W1': w1,
            'b1': np.asarray(intercepts, dtype=np.float64), 'W2': w2}
