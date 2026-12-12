"""Hand-specified neonatal mortality score; no data or fitted parameters.

All effects are on an approximate log-odds scale.  The gestation and weight
curves are joint, conditional contributions, not two marginal risk curves.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 78 or len(idx) != 78:
        raise ValueError('Expected 78 distinct birth-certificate features')
    if len(classes) != 2 or set(classes) != {
        'no_neonatal_death', 'neonatal_death'
    }:
        raise ValueError('Unexpected classes')

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -7.50
    hidden_rows = []
    hidden_biases = []
    hidden_effects = []

    def add_linear(name, effect, reference=0.0):
        nonlocal intercept
        linear[idx[name]] += effect
        intercept -= effect * reference

    def hinge(terms, bias, effect):
        """Add effect * max(0, sum(terms[name] * x[name]) + bias)."""
        if abs(effect) < 1e-12:
            return
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        # Identical hinges can serve several clinical contributions.
        for j, (old_row, old_bias) in enumerate(
            zip(hidden_rows, hidden_biases)
        ):
            if bias == old_bias and np.array_equal(row, old_row):
                hidden_effects[j] += effect
                return
        hidden_rows.append(row)
        hidden_biases.append(float(bias))
        hidden_effects.append(float(effect))

    def curve(name, knots, values, flatten_right=False):
        """Encode a manually specified piecewise linear curve exactly."""
        nonlocal intercept
        slopes = [
            (values[j + 1] - values[j]) / (knots[j + 1] - knots[j])
            for j in range(len(knots) - 1)
        ]
        add_linear(name, slopes[0], knots[0])
        intercept += values[0]
        for j in range(1, len(knots) - 1):
            hinge({name: 1.0}, -knots[j], slopes[j] - slopes[j - 1])
        if flatten_right:
            hinge({name: 1.0}, -knots[-1], -slopes[-1])

    # Maturity: the largest change in survival is around the threshold of
    # viability.  Each additional week matters progressively less thereafter.
    # These increments allow for a separate birth-weight contribution below.
    curve(
        'gestational_age_weeks',
        [20, 21, 22, 23, 24, 25, 26, 28, 30, 32, 34, 36, 37, 38, 39,
         40, 42, 44],
        [7.60, 6.80, 5.65, 4.70, 3.95, 3.45, 3.05, 2.40, 1.85, 1.30,
         0.86, 0.46, 0.29, 0.13, 0.00, 0.00, 0.22, 0.50],
        flatten_right=True,
    )

    # Size: large gains in survival below 1,500 g, a broad low-risk region
    # around 3,000--4,000 g, and a restrained macrosomia penalty.
    curve(
        'birth_weight_grams',
        [300, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500,
         5500],
        [4.90, 3.45, 2.60, 1.95, 1.12, 0.58, 0.22, 0.04, 0.00, 0.025,
         0.16, 0.55],
    )

    # Low weight relative to gestation can reflect growth restriction or an
    # unobserved serious anomaly.  This is a rough lower-weight envelope, not
    # a claimed growth-chart percentile.  Multiples have a lower envelope.
    growth_deficit = {
        'gestational_age_weeks': 170.0,
        'birth_weight_grams': -1.0,
        'plurality': -150.0,
        'male': 45.0,
    }
    # Singleton female envelope: 170 * weeks - 3950 grams.
    hinge(growth_deficit, -3800.0, 0.0012)
    hinge(growth_deficit, -4200.0, 0.0008)

    # Modest residual maternal and social associations, after conditioning on
    # gestation and size.  Race/origin coefficients are descriptive proxies
    # for unequal circumstances, not biological or causal risk multipliers.
    add_linear('mother_born_outside_us', -0.12)
    add_linear('mother_education', -0.035, 4.0)
    for name, effect in {
        'mother_non_hispanic_black': 0.13,
        'mother_non_hispanic_american_indian_alaska_native': 0.06,
        'mother_non_hispanic_asian': -0.10,
        'mother_non_hispanic_pacific_islander': 0.08,
        'mother_non_hispanic_multiple_races': 0.03,
        'mother_hispanic': -0.02,
        'payment_medicaid': 0.10,
        'payment_self_pay': 0.18,
        'payment_other': 0.05,
        'wic': -0.04,
    }.items():
        add_linear(name, effect)

    hinge({'mother_age_years': -1.0}, 18.0, 0.025)
    hinge({'mother_age_years': 1.0}, -35.0, 0.015)
    hinge({'mother_age_years': 1.0}, -40.0, 0.030)
    hinge({'prepregnancy_bmi': -1.0}, 18.5, 0.030)
    hinge({'prepregnancy_bmi': 1.0}, -30.0, 0.015)
    hinge({'prepregnancy_bmi': 1.0}, -40.0, 0.008)
    hinge({'live_birth_order': 1.0}, -4.0, 0.035)
    add_linear('previous_other_pregnancy_outcomes', 0.035)
    hinge({'previous_other_pregnancy_outcomes': 1.0}, -4.0, -0.035)
    # Birth-to-birth interval is not interpregnancy interval.  Only a very
    # short interval in a singleton receives a small increment; the code 3
    # for another infant of the same multiple delivery must not raise risk.
    hinge(
        {'months_since_last_live_birth': -1.0, 'plurality': -18.0},
        36.0, 0.012,
    )

    add_linear('no_prenatal_care', 0.55)
    hinge({'prenatal_care_start_month': 1.0}, -3.0, 0.020)
    # Allow shorter pregnancies to have fewer visits.  Visits above this
    # rough schedule do not buy unlimited protection.
    hinge(
        {'gestational_age_weeks': 0.5, 'prenatal_visits': -1.0},
        -8.0, 0.055,
    )
    add_linear('cigarettes_first_trimester', 0.012)
    add_linear('cigarettes_second_trimester', 0.012)
    hinge(
        {'cigarettes_first_trimester': 1.0,
         'cigarettes_second_trimester': 1.0},
        -30.0, -0.012,
    )
    # Third-trimester smoking is deliberately unused: its structural fill
    # before 27 weeks should not be treated as evidence of smoking cessation.

    for name, effect in {
        'prepregnancy_diabetes': 0.50,
        'gestational_diabetes': -0.08,
        'prepregnancy_hypertension': 0.10,
        'gestational_hypertension': -0.10,
        'eclampsia': 0.35,
        'previous_preterm_birth': 0.03,
        'infertility_treatment': 0.05,
        'assisted_reproductive_technology': 0.06,
        'gonorrhea': 0.05,
        'syphilis': 0.50,
        'chlamydia': 0.04,
        'hepatitis_c': 0.06,
        'external_cephalic_version_failed': 0.08,
        'labor_induced': -0.12,
        'labor_augmented': -0.06,
        'steroids_for_fetal_lung_maturation': 0.08,
        'antibiotics_during_labor': -0.04,
        'chorioamnionitis': 0.33,
        'presentation_breech': 0.42,
        'presentation_other': 0.55,
        'delivery_forceps': 0.10,
        'delivery_vacuum': 0.06,
        'delivery_cesarean': 0.12,
        'cesarean_after_trial_of_labor': 0.13,
        'attendant_certified_nurse_midwife': -0.16,
        'attendant_other_midwife': 0.03,
        'attendant_other': 0.45,
        'mother_transferred_in': 0.55,
        'birthplace_freestanding_birth_center': 0.12,
        'birthplace_home_intended': 0.45,
        'birthplace_home_not_intended': 0.80,
        'birthplace_home_intent_not_known': 0.60,
        'birthplace_clinic_or_doctors_office': 0.40,
        'birthplace_other': 0.70,
    }.items():
        add_linear(name, effect)
    add_linear('epidural_or_spinal_anesthesia', -0.20, 1.0)
    add_linear('plurality', 0.04, 1.0)
    hinge({'plurality': 1.0}, -2.0, 0.08)
    add_linear('set_order', 0.06, 1.0)
    add_linear('male', 0.20)

    def early_effect(flag, cutoff, effect):
        """effect * flag * clip(cutoff - weeks, 0, 20), for binary flag."""
        hinge({'gestational_age_weeks': -1.0}, cutoff, effect)
        hinge(
            {'gestational_age_weeks': -1.0, flag: -20.0},
            cutoff, -effect,
        )

    # Treatment and active-care selection have different implications at the
    # edge of viability than at term.  These are predictive associations,
    # not estimates of what changing the treatment would do.
    early_effect('steroids_for_fetal_lung_maturation', 34.0, -0.060)
    early_effect('delivery_cesarean', 32.0, -0.100)
    early_effect('male', 34.0, 0.015)
    # The hospital association also grows with the need for immediate care.
    hinge({'gestational_age_weeks': -1.0}, 34.0, 0.045)
    hinge(
        {'gestational_age_weeks': -1.0, 'birthplace_hospital': 20.0},
        14.0, -0.045,
    )
    hinge(
        {'presentation_breech': 1.0, 'presentation_other': 1.0,
         'delivery_cesarean': -1.0},
        0.0, 0.65,
    )

    # Omitted features have exactly zero weight.  In particular, do not add
    # repeated effects for nested categories, previous cesarean counts, or
    # gestation-dependent weight gain without strong conditional evidence.
    active = [j for j, value in enumerate(hidden_effects) if abs(value) > 1e-12]
    if not 1 <= len(active) <= 64:
        raise ValueError('Hidden-layer size outside the permitted range')
    death = classes.index('neonatal_death')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, len(active)), dtype=np.float64)
    W0[death] = linear
    b[death] = intercept
    W2[death] = np.asarray(hidden_effects, dtype=np.float64)[active]
    return {
        'W0': W0,
        'b': b,
        'W1': np.asarray(hidden_rows, dtype=np.float64)[active],
        'b1': np.asarray(hidden_biases, dtype=np.float64)[active],
        'W2': W2,
    }
