"""Hand-specified neonatal mortality ranking; no data or fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("neonatal_death")
    if len(features) != 78 or len(idx) != 78 or len(classes) != 2:
        raise ValueError("Expected the task's 78 features and two classes")

    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[death] = -7.25
    hidden_rows, hidden_bias, hidden_output = [], [], []

    def linear(name, coefficient, center=0.0):
        w0[death, idx[name]] += coefficient
        bias[death] -= coefficient * center

    def hinge(coefficients, offset, effect):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_bias.append(float(offset))
        hidden_output.append(float(effect))

    def curve(name, points):
        """Continuous linear interpolation, constant beyond the endpoint knots."""
        bias[death] += points[0][1]
        previous_slope = 0.0
        for i, (knot, value) in enumerate(points):
            slope = 0.0
            if i + 1 < len(points):
                next_knot, next_value = points[i + 1]
                slope = (next_value - value) / (next_knot - knot)
            hinge({name: 1.0}, -knot, slope - previous_slope)
            previous_slope = slope

    # Jointly chosen contributions: neither curve is a marginal risk estimate.
    # The largest changes occur near viability; term gestation has a shallow U.
    curve("gestational_age_weeks", (
        (17.0, 6.20), (20.0, 5.20), (22.0, 3.95), (23.0, 3.25),
        (24.0, 2.80), (25.0, 2.35), (26.0, 2.00), (28.0, 1.50),
        (30.0, 1.12), (32.0, 0.86), (34.0, 0.61), (36.0, 0.33),
        (37.0, 0.18), (38.0, 0.06), (39.0, 0.00), (40.0, 0.02),
        (41.0, 0.10), (42.0, 0.27), (44.0, 0.65),
    ))
    curve("birth_weight_grams", (
        (100.0, 6.80), (250.0, 5.90), (400.0, 5.15),
        (500.0, 4.55), (600.0, 3.95), (750.0, 3.20),
        (1000.0, 2.55), (1250.0, 2.10), (1500.0, 1.65),
        (2000.0, 1.12), (2500.0, 0.55), (3000.0, 0.12),
        (3500.0, -0.06), (4000.0, 0.00), (4500.0, 0.20),
        (5000.0, 0.50), (6000.0, 1.10),
    ))

    # Approximate small-for-gestation penalty, with a modest plurality/sex
    # adjustment. This is a ranking heuristic, not a clinical growth chart.
    hinge({"gestational_age_weeks": 200.0, "birth_weight_grams": -1.0,
           "plurality": -180.0, "male": 60.0}, -4850.0, 0.0020)
    # Very large size relative to gestation can also signal pathology or a
    # discordant gestational estimate. Keep this much weaker than small size.
    hinge({"birth_weight_grams": 1.0, "gestational_age_weeks": -200.0},
          3400.0, 0.0004)

    # Small residual associations after conditioning on gestation and weight.
    # Social/demographic coefficients are descriptive, not biological effects.
    effects = {
        "mother_born_outside_us": -0.08,
        "mother_non_hispanic_black": 0.10,
        "mother_non_hispanic_american_indian_alaska_native": 0.12,
        "mother_non_hispanic_asian": -0.03,
        "mother_non_hispanic_pacific_islander": 0.12,
        "mother_non_hispanic_multiple_races": 0.03,
        "mother_hispanic": -0.03,
        "no_prenatal_care": 0.45,
        "prepregnancy_diabetes": 0.50,
        "gestational_diabetes": -0.03,
        "prepregnancy_hypertension": 0.08,
        "gestational_hypertension": -0.12,
        "eclampsia": 0.35,
        "previous_preterm_birth": -0.08,
        "infertility_treatment": 0.04,
        "assisted_reproductive_technology": 0.08,
        "previous_cesarean": -0.06,
        "gonorrhea": 0.08,
        "syphilis": 0.65,
        "chlamydia": 0.03,
        "hepatitis_c": 0.08,
        "external_cephalic_version_failed": 0.12,
        "labor_induced": -0.10,
        "labor_augmented": -0.05,
        "steroids_for_fetal_lung_maturation": -0.60,
        "antibiotics_during_labor": -0.03,
        "chorioamnionitis": 0.50,
        "epidural_or_spinal_anesthesia": -0.25,
        "presentation_breech": 0.55,
        "presentation_other": 0.70,
        "delivery_forceps": 0.18,
        "delivery_vacuum": 0.08,
        "delivery_cesarean": 0.12,
        "cesarean_after_trial_of_labor": 0.18,
        "attendant_certified_nurse_midwife": -0.10,
        "attendant_other": 0.85,
        "mother_transferred_in": 0.60,
        "payment_medicaid": 0.06,
        "payment_self_pay": 0.16,
        "payment_other": 0.03,
        "birthplace_freestanding_birth_center": 0.10,
        "birthplace_home_intended": 0.25,
        "birthplace_home_not_intended": 0.85,
        "birthplace_home_intent_not_known": 0.50,
        "birthplace_clinic_or_doctors_office": 0.55,
        "birthplace_other": 0.95,
        "male": 0.22,
    }
    for name, effect in effects.items():
        linear(name, effect)
    linear("mother_education", -0.035, 4.0)
    linear("prenatal_care_start_month", 0.035, 3.0)
    linear("plurality", -0.16, 1.0)
    linear("set_order", 0.06, 1.0)

    hinge({"mother_age_years": -1.0}, 18.0, 0.04)
    hinge({"mother_age_years": 1.0}, -32.0, 0.03)
    hinge({"mother_age_years": 1.0}, -40.0, 0.02)
    hinge({"prepregnancy_bmi": -1.0}, 18.5, 0.04)
    hinge({"prepregnancy_bmi": 1.0}, -30.0, 0.023)
    hinge({"prepregnancy_bmi": 1.0}, -55.0, -0.023)

    # Saturating smoking dose. Exclude trimester 3 because it is structurally
    # missing before 27 weeks; avoid adding four correlated smoking effects.
    smoking = {"cigarettes_before_pregnancy": 0.10,
               "cigarettes_first_trimester": 0.35,
               "cigarettes_second_trimester": 0.55}
    for name, fraction in smoking.items():
        linear(name, 0.018 * fraction)
    hinge(smoking, -10.0, -0.012)
    hinge(smoking, -30.0, -0.006)

    # Cap a visit deficit at eight visits; do not penalize ordinary truncation
    # of prenatal care by an extremely early delivery.
    visits = {"gestational_age_weeks": 0.65, "prenatal_visits": -1.0}
    hinge(visits, -17.0, 0.11)
    hinge(visits, -25.0, -0.11)

    # A binary-gated ramp uses two ReLUs. The gate shifts inactive ramps beyond
    # possible gestational ages; no multiplication of input features is needed.
    steroids = {"gestational_age_weeks": 1.0,
                "steroids_for_fetal_lung_maturation": 32.0}
    hinge(steroids, -62.0, 0.15)
    hinge(steroids, -70.0, -0.15)

    cesarean = {"gestational_age_weeks": -1.0, "delivery_cesarean": 40.0}
    hinge(cesarean, -6.0, -0.065)
    hinge(cesarean, -16.0, 0.065)
    hinge({"presentation_breech": 1.0, "delivery_cesarean": -1.0},
          0.0, 0.65)
    hinge({"presentation_other": 1.0, "delivery_cesarean": -1.0},
          0.0, 0.45)

    anesthesia = {"gestational_age_weeks": -1.0,
                  "epidural_or_spinal_anesthesia": 40.0}
    hinge(anesthesia, -8.0, -0.025)
    hinge(anesthesia, -18.0, 0.025)

    hinge({"gestational_age_weeks": 0.9, "weight_gain_pounds": -1.0},
          -18.0, 0.009)
    # The 0--3-month code for earlier infants in a plural delivery is not a
    # short interpregnancy interval. The plurality gate excludes those births.
    hinge({"months_since_last_live_birth": -1.0, "plurality": -20.0},
          38.0, 0.018)
    hinge({"months_since_last_live_birth": 1.0}, -120.0, 0.001)
    linear("previous_other_pregnancy_outcomes", 0.035)
    hinge({"previous_other_pregnancy_outcomes": 1.0}, -4.0, -0.035)
    hinge({"live_birth_order": -1.0}, 2.0, 0.06)
    hinge({"live_birth_order": 1.0}, -4.0, 0.035)

    transfer = {"gestational_age_weeks": 1.0, "mother_transferred_in": 32.0}
    hinge(transfer, -64.0, 0.045)
    hinge(transfer, -72.0, -0.045)

    hidden_count = len(hidden_rows)
    if hidden_count > 64:
        raise ValueError("Too many hidden units")
    w2 = np.zeros((2, hidden_count), dtype=np.float64)
    w2[death] = hidden_output
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_bias, dtype=np.float64),
        "W2": w2,
    }
