"""Hand-written associations for prevalent, self-reported CHD or MI.

Every coefficient is a fixed epidemiological judgment. No data are read and
no parameters are estimated. Scores are ranking scores, not calibrated risks.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    negative = classes.index("no_chd_or_mi")
    positive = classes.index("chd_or_mi")
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -3.75
    hidden_rows = []
    hidden_biases = []
    hidden_effects = []

    def add_linear(name, coefficient, reference=0.0):
        nonlocal intercept
        linear[idx[name]] += coefficient
        intercept -= coefficient * reference

    def add_hinge(terms, offset, effect):
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(offset)
        hidden_effects.append(effect)

    def add_curve(name, values, reference):
        """Encode a specified piecewise-linear curve on categories 1, 2, ... ."""
        nonlocal intercept
        slopes = np.diff(np.asarray(values, dtype=np.float64))
        add_linear(name, float(slopes[0]), reference=1.0)
        intercept += values[0] - values[reference - 1]
        for knot in range(2, len(values)):
            change = float(slopes[knot - 1] - slopes[knot - 2])
            if change != 0.0:
                add_hinge({name: 1.0}, -float(knot), change)

    # Age effects are conditional on the separately modeled diagnoses and
    # health status. Increments peak in middle age and taper in old age.
    add_curve(
        "Age",
        (-2.30, -2.12, -1.87, -1.55, -1.20, -0.86, -0.54,
         -0.25, 0.00, 0.23, 0.43, 0.61, 0.76),
        reference=9,
    )
    add_linear("Sex", 0.68)

    # These coefficients apply at age category 9 (60--64). The modest
    # age interaction gives vascular histories more relative weight when
    # they occur unusually early. For binary d and ages 1..13,
    # relu(Age + 12*d - 13) = d*(Age - 1).
    for name, at_age_nine, attenuation in (
        ("Diabetes_binary", 0.40, 0.0125),
        ("HighBP", 0.50, 0.015),
        ("Smoker", 0.40, 0.005),
        ("Stroke", 0.95, 0.020),
    ):
        add_linear(name, at_age_nine + 8.0 * attenuation)
        add_hinge({"Age": 1.0, name: 12.0}, -13.0, -attenuation)
    add_linear("HighChol", 0.64)

    # A prevalent diagnosis also carries information about current health
    # and functional limitations. Keep correlated disability measures modest.
    add_curve("GenHlth", (0.00, 0.30, 0.85, 1.43, 1.93), reference=3)
    add_linear("DiffWalk", 0.30)
    add_linear("PhysHlth", 0.012)
    add_hinge({"PhysHlth": 1.0}, -10.0, -0.008)
    add_linear("MentHlth", 0.002)

    # BMI has little additional positive information once diabetes, BP,
    # lipids and general health are supplied. Allow a small low-BMI/frailty
    # signal and cap the weak inverse association above BMI 40.
    add_linear("BMI", -0.010, reference=27.0)
    add_hinge({"BMI": -1.0}, 22.0, 0.025)
    add_hinge({"BMI": 1.0}, -40.0, 0.010)

    # Lifestyle and socioeconomic measures are weak conditional signals.
    add_linear("PhysActivity", -0.10, reference=1.0)
    add_linear("Fruits", -0.025, reference=1.0)
    add_linear("Veggies", -0.035, reference=1.0)
    add_linear("Education", -0.04, reference=5.0)
    add_linear("Income", -0.04, reference=6.0)
    add_linear("NoDocbcCost", 0.12)

    # These predict ascertainment and behavior after illness, rather than
    # causal protection or harm. Heavy drinking can decline after diagnosis.
    add_linear("CholCheck", 0.30, reference=1.0)
    add_linear("AnyHealthcare", 0.15, reference=1.0)
    add_linear("HvyAlcoholConsump", -0.25)

    # Symmetric logits preserve the intended score as positive minus negative.
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    effects = np.asarray(hidden_effects, dtype=np.float64)
    w0[positive], w0[negative] = 0.5 * linear, -0.5 * linear
    b[positive], b[negative] = 0.5 * intercept, -0.5 * intercept
    w2[positive], w2[negative] = 0.5 * effects, -0.5 * effects
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
