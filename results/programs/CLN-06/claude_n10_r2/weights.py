"""Hand-set model of neonatal death (death at 0-27 days) from facts known at delivery.

Score = log-odds of neonatal death, built as
  A_GA * f(gestational age) + A_BW * g(birth weight)       (piecewise-linear, via ReLU hinges)
  + interactions of very preterm birth with signs of active obstetric management
  + small adjustments for maternal, pregnancy, labour and delivery factors.
No weight is fitted; every number below is a prior from perinatal epidemiology.
"""
import numpy as np

# Weight of the two univariate log-odds curves in the combined score.  They are highly
# correlated, so each gets a little more than half its own weight.
A_GA = 0.6
A_BW = 0.55
# Common multiplier of all the other (non gestational age / birth weight curve) terms.
COV_SCALE = 1.0
# Shift so that a typical term birth scores about its true log-odds (affects only score > 0).
CALIB = 1.9

# Approximate marginal neonatal log-odds by completed weeks of gestation (US cohorts).
GA_CURVE = [
    (20, 3.0), (21, 2.4), (22, 1.2), (23, 0.0), (24, -1.2), (25, -1.9), (26, -2.4),
    (28, -3.2), (30, -3.85), (32, -4.5), (34, -5.3), (36, -6.1), (37, -6.6),
    (38, -7.15), (39, -7.5), (40, -7.55), (41, -7.45), (42, -7.3), (44, -7.0),
]
# Approximate marginal neonatal log-odds by birth weight in grams.
BW_CURVE = [
    (300, 3.0), (400, 2.0), (500, 1.0), (600, -0.3), (700, -1.1), (800, -1.7),
    (1000, -2.5), (1250, -3.1), (1500, -3.6), (2000, -4.5), (2500, -5.6),
    (3000, -6.9), (3500, -7.5), (4000, -7.6), (4500, -7.4), (5000, -7.0),
]

# Linear log-odds adjustments (conditional on gestational age and birth weight).
LINEAR = {
    "mother_born_outside_us": -0.10,
    "mother_education": -0.05,
    "mother_non_hispanic_white": 0.0,
    "mother_non_hispanic_black": 0.12,
    "mother_non_hispanic_american_indian_alaska_native": 0.30,
    "mother_non_hispanic_asian": -0.10,
    "mother_non_hispanic_pacific_islander": 0.15,
    "mother_non_hispanic_multiple_races": 0.05,
    "mother_hispanic": -0.05,
    "previous_other_pregnancy_outcomes": 0.06,
    "no_prenatal_care": 0.50,
    "prenatal_visits": -0.02,
    "wic": -0.10,
    "mother_height_inches": -0.01,
    "prepregnancy_diabetes": 0.40,
    "gestational_diabetes": -0.15,
    "prepregnancy_hypertension": 0.15,
    "gestational_hypertension": -0.20,
    "eclampsia": 0.20,
    "assisted_reproductive_technology": -0.10,
    "syphilis": 0.40,
    "gonorrhea": 0.10,
    "chlamydia": 0.05,
    "hepatitis_c": 0.10,
    "labor_induced": -0.10,
    "labor_augmented": -0.10,
    "steroids_for_fetal_lung_maturation": -0.20,
    "antibiotics_during_labor": -0.10,
    "chorioamnionitis": 0.30,
    "epidural_or_spinal_anesthesia": -0.15,
    "presentation_breech": 0.30,
    "presentation_other": 0.40,
    "delivery_forceps": 0.15,
    "delivery_vacuum": 0.0,
    "delivery_cesarean": 0.20,
    "cesarean_after_trial_of_labor": 0.20,
    "attendant_other_midwife": 0.30,
    "attendant_other": 0.50,
    "mother_transferred_in": 0.40,
    "payment_medicaid": 0.10,
    "payment_self_pay": 0.30,
    "birthplace_home_intended": 0.40,
    "birthplace_home_not_intended": 1.00,
    "birthplace_home_intent_not_known": 1.00,
    "birthplace_clinic_or_doctors_office": 0.60,
    "birthplace_other": 0.80,
    "plurality": 0.10,      # per extra fetus
    "set_order": 0.10,      # later-born in a plural delivery
    "male": 0.20,
}


def _hinges(curve):
    """Piecewise-linear curve (flat outside the knots) as v0 + sum c_k relu(x - x_k)."""
    xs = [p[0] for p in curve]
    ys = [p[1] for p in curve]
    slopes = [0.0] + [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)] + [0.0]
    out = [(xs[k], slopes[k + 1] - slopes[k]) for k in range(len(xs))]
    return ys[0], out


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)
    bias = 0.0
    units = []  # (weight vector over x, bias, output weight)

    def unit(coefs, b, out):
        v = np.zeros(n)
        for name, c in coefs.items():
            v[idx[name]] = c
        units.append((v, b, out))

    ga, bw = "gestational_age_weeks", "birth_weight_grams"

    v0, hs = _hinges(GA_CURVE)
    bias += A_GA * v0
    for xk, c in hs:
        unit({ga: 1.0}, -xk, A_GA * c)
    v0, hs = _hinges(BW_CURVE)
    bias += A_BW * v0
    for xk, c in hs:
        unit({bw: 1.0 / 100.0}, -xk / 100.0, A_BW * c * 100.0)
    n_curve = len(units)

    # Very preterm birth x active management: steroids or a cesarean at 22-27 weeks signal
    # intent to resuscitate; b * relu(28 - GA) built as relu(28 - GA - 40 (1 - b)).
    for name, per_week in [("steroids_for_fetal_lung_maturation", -0.12),
                           ("delivery_cesarean", -0.08),
                           ("labor_induced", 0.10)]:
        unit({ga: -1.0, name: 40.0}, 28.0 - 40.0, per_week)

    # Smoking during pregnancy: any smoking, capped (98 = 98+ would otherwise dominate).
    cig = {"cigarettes_first_trimester": 1.0, "cigarettes_second_trimester": 1.0,
           "cigarettes_third_trimester": 1.0}
    unit(cig, 0.0, 0.15)
    unit(cig, -1.0, -0.15)
    unit(cig, -1.0, 0.004)
    unit(cig, -40.0, -0.004)

    # Mother's age: teenage and older mothers.
    unit({"mother_age_years": -1.0}, 20.0, 0.05)
    unit({"mother_age_years": 1.0}, -35.0, 0.03)
    # Obesity before pregnancy.
    unit({"prepregnancy_bmi": 1.0}, -30.0, 0.025)
    # Short interval since the previous live birth (codes 0-3 = plural delivery, excluded).
    unit({"months_since_last_live_birth": -1.0}, 15.0, 0.02)
    unit({"months_since_last_live_birth": -1.0}, 4.0, -0.02)
    # First birth and high parity.
    unit({"live_birth_order": -1.0}, 2.0, 0.10)
    unit({"live_birth_order": 1.0}, -4.0, 0.05)

    for name, c in LINEAR.items():
        w[idx[name]] += COV_SCALE * c
    # plurality/set_order are 1 for a singleton.
    bias -= COV_SCALE * (LINEAR["plurality"] + LINEAR["set_order"])
    units = units[:n_curve] + [(v, b_, COV_SCALE * o) for v, b_, o in units[n_curve:]]
    bias += CALIB

    H = len(units)
    assert H <= 64, H
    W1 = np.stack([u[0] for u in units])
    b1 = np.array([u[1] for u in units])
    W2 = np.zeros((2, H))
    W2[1] = [u[2] for u in units]
    W0 = np.zeros((2, n))
    W0[1] = w
    b = np.array([0.0, bias])
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
