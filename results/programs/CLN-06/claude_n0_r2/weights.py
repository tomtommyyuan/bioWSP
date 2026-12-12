"""Hand-set model of neonatal death (0-27 days) from facts known at delivery.

Score = log-odds-like risk. Built from:
  * a piecewise-linear log-odds curve of gestational age (GA) and one of birth
    weight (BW), each set from published U.S. GA- and BW-specific neonatal
    mortality, averaged (the two are strongly correlated, so averaging keeps the
    marginal range for concordant pairs and shrinks discordant ones);
  * corrections where BW is wildly discordant with GA (GA likely misrecorded);
  * interactions with prematurity for markers of active perinatal management
    (antenatal steroids, cesarean) and for induction at periviable GA;
  * small adjustments for maternal, pregnancy, labour and delivery factors.
No weight was fitted to data.
"""
import numpy as np


# Gestational age (completed weeks) -> approximate neonatal log-odds.
GA_KNOTS = [20, 22, 23, 24, 25, 26, 28, 30, 32, 34, 36, 37, 38, 39, 40, 41, 42]
GA_VALS = [3.0, 1.2, 0.0, -1.0, -1.7, -2.2, -2.9, -3.6, -4.3, -5.0, -5.7,
           -6.2, -6.8, -7.2, -7.35, -7.3, -7.1]

# Birth weight (grams) -> approximate neonatal log-odds.
BW_KNOTS = [300, 450, 550, 650, 750, 900, 1100, 1300, 1500, 1750, 2000, 2250,
            2500, 2750, 3000, 3500, 4000, 4500, 5000]
BW_VALS = [3.0, 1.8, 0.2, -0.7, -1.4, -2.1, -2.75, -3.25, -3.65, -4.15, -4.6,
           -5.1, -5.6, -6.25, -6.75, -7.15, -7.3, -7.2, -6.9]

W_GA = 0.5
W_BW = 0.5


def _pwl(knots, vals):
    """f(x) = c + a*x + sum_k d_k relu(x - knot_k), linear extrapolation."""
    slopes = [(vals[i + 1] - vals[i]) / (knots[i + 1] - knots[i])
              for i in range(len(knots) - 1)]
    a = slopes[0]
    c = vals[0] - a * knots[0]
    hinges = [(knots[k], slopes[k] - slopes[k - 1]) for k in range(1, len(slopes))]
    return a, c, hinges


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("neonatal_death")

    w0 = np.zeros(D)
    bias = 0.0
    W1_rows, b1_list, w2_list = [], [], []

    def lin(name, w):
        w0[idx[name]] += w

    def unit(coefs, b, out):
        row = np.zeros(D)
        for name, v in coefs.items():
            row[idx[name]] += v
        W1_rows.append(row)
        b1_list.append(b)
        w2_list.append(out)

    ga, bw = "gestational_age_weeks", "birth_weight_grams"

    # ---- main GA and BW curves ----------------------------------------
    for name, knots, vals, wt in ((ga, GA_KNOTS, GA_VALS, W_GA),
                                  (bw, BW_KNOTS, BW_VALS, W_BW)):
        a, c, hinges = _pwl(knots, vals)
        lin(name, wt * a)
        bias += wt * c
        for k, d in hinges:
            unit({name: 1.0}, -k, wt * d)

    # ---- BW / GA discordance ----------------------------------------------
    # Rough median BW for GA: E(ga) = 3400 + 190 (ga - 39).
    # BW far above expected (>1500 g): GA probably misrecorded; trust BW.
    unit({bw: 1.0, ga: -190.0}, 190.0 * 39 - 3400 - 1500, -0.002)
    unit({bw: 1.0, ga: -190.0}, 190.0 * 39 - 3400 - 4000, +0.002)  # cap at -5
    # BW far below expected (>1500 g deficit): trust the (measured) BW more.
    unit({bw: -1.0, ga: 190.0}, 3400 - 190.0 * 39 - 1500, 0.0015)

    # ---- prematurity interactions (gate with a large constant) ---------
    G = 100.0
    # Antenatal steroids: active management / lung maturation; benefit grows
    # with prematurity below 34 weeks.
    lin("steroids_for_fetal_lung_maturation", -0.2)
    unit({"steroids_for_fetal_lung_maturation": G, ga: -1.0}, 34.0 - G, -0.07)
    # Cesarean: slight excess risk at term (fetal distress), but at periviable
    # GA it marks a decision to treat actively.
    lin("delivery_cesarean", 0.1)
    unit({"delivery_cesarean": G, ga: -1.0}, 30.0 - G, -0.09)
    # Induction: favourable at term (planned), but at periviable GA it often
    # means delivery with comfort care.
    lin("labor_induced", -0.2)
    unit({"labor_induced": G, ga: -1.0}, 26.0 - G, 0.15)

    # ---- infant ----------------------------------------------------------
    lin("male", 0.15)
    lin("plurality", -0.2)          # twin BW is low for GA by nature
    bias += 0.2
    lin("set_order", 0.1)
    bias -= 0.1

    # ---- mother ----------------------------------------------------------
    unit({"mother_age_years": -1.0}, 18.0, 0.06)   # teen mothers
    unit({"mother_age_years": 1.0}, -38.0, 0.04)   # older mothers
    lin("mother_born_outside_us", -0.12)
    lin("mother_education", -0.05)
    bias += 0.2
    lin("mother_non_hispanic_black", 0.08)
    lin("mother_non_hispanic_american_indian_alaska_native", 0.25)
    lin("mother_non_hispanic_pacific_islander", 0.2)
    lin("mother_non_hispanic_asian", -0.1)
    lin("mother_hispanic", -0.05)
    lin("mother_non_hispanic_multiple_races", 0.05)
    unit({"mother_height_inches": -1.0}, 61.0, 0.03)
    unit({"prepregnancy_bmi": 1.0}, -30.0, 0.02)
    unit({"prepregnancy_bmi": 1.0}, -50.0, -0.02)   # cap
    lin("previous_other_pregnancy_outcomes", 0.06)
    unit({"months_since_last_live_birth": -1.0}, 15.0, 0.012)
    lin("live_birth_order", 0.03)
    bias -= 0.06

    # ---- prenatal care / social -------------------------------------------
    lin("no_prenatal_care", 0.35)
    unit({"prenatal_visits": -1.0}, 6.0, 0.06)
    lin("prenatal_care_start_month", 0.03)
    bias -= 0.09
    lin("wic", -0.08)
    lin("payment_medicaid", 0.08)
    lin("payment_self_pay", 0.3)
    lin("payment_other", 0.05)
    # Smoking during pregnancy, capped at 20/day.
    lin("cigarettes_first_trimester", 0.006)
    lin("cigarettes_third_trimester", 0.006)
    unit({"cigarettes_first_trimester": 1.0}, -20.0, -0.006)
    unit({"cigarettes_third_trimester": 1.0}, -20.0, -0.006)

    # ---- pregnancy risk factors / infections -----------------------------
    lin("prepregnancy_diabetes", 0.35)
    lin("gestational_diabetes", -0.1)
    lin("prepregnancy_hypertension", 0.12)
    lin("gestational_hypertension", -0.1)
    lin("eclampsia", 0.2)
    lin("previous_preterm_birth", 0.08)
    lin("infertility_treatment", -0.05)
    lin("assisted_reproductive_technology", -0.05)
    lin("previous_cesarean", -0.05)
    lin("syphilis", 0.3)
    lin("gonorrhea", 0.1)
    lin("chlamydia", 0.02)
    lin("hepatitis_c", 0.15)
    lin("hepatitis_b", 0.05)

    # ---- labour and delivery -------------------------------------------
    lin("external_cephalic_version_failed", 0.1)
    lin("labor_augmented", -0.1)
    lin("antibiotics_during_labor", -0.1)
    lin("chorioamnionitis", 0.35)
    lin("epidural_or_spinal_anesthesia", -0.3)
    lin("presentation_breech", 0.3)
    lin("presentation_other", 0.4)
    lin("delivery_forceps", 0.15)
    lin("delivery_vacuum", 0.1)
    lin("cesarean_after_trial_of_labor", 0.15)
    lin("attendant_certified_nurse_midwife", -0.2)
    lin("attendant_other_midwife", 0.2)
    lin("attendant_other", 0.5)
    lin("mother_transferred_in", 0.4)
    lin("birthplace_freestanding_birth_center", 0.1)
    lin("birthplace_home_intended", 0.3)
    lin("birthplace_home_not_intended", 1.0)
    lin("birthplace_home_intent_not_known", 0.8)
    lin("birthplace_clinic_or_doctors_office", 0.6)
    lin("birthplace_other", 0.9)

    H = len(W1_rows)
    assert 1 <= H <= 64, H
    W0 = np.zeros((2, D))
    W0[pos] = w0
    b = np.zeros(2)
    b[pos] = bias
    W2 = np.zeros((2, H))
    W2[pos] = np.array(w2_list)
    return {
        "W0": W0,
        "b": b,
        "W1": np.array(W1_rows),
        "b1": np.array(b1_list, dtype=float),
        "W2": W2,
    }
