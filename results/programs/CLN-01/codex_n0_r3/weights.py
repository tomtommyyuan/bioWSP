import numpy as np


def build(features, classes):
    """Construct a fixed, expert-specified score; no training or data access.

    A linear term plus ReLU hinges represents continuous piecewise-linear
    effects. All coefficients below are deliberately hand-set assumptions.
    The output is a ranking score, not a validated probability of disease.
    """
    expected_features = (
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
        "Income",
    )
    if len(features) != 21 or set(features) != set(expected_features):
        raise ValueError("Expected the 21 named BRFSS health indicators")
    if len(classes) != 2 or set(classes) != {"no_diabetes", "diabetes"}:
        raise ValueError("Expected no_diabetes and diabetes classes")

    index = {name: position for position, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    # Reference: BMI 25, age 45-49, very good health, education 5, income 6,
    # cholesterol checked, insured, and other binary indicators zero.
    # This intercept is heuristic and has no effect on AUROC.
    intercept = -3.65
    hidden_rows = []
    hidden_biases = []
    hidden_coefficients = []

    def add_linear(name, coefficient, reference=0.0):
        nonlocal intercept
        linear[index[name]] += coefficient
        intercept -= coefficient * reference

    def add_hinge(terms, bias, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[index[name]] = value
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_coefficients.append(coefficient)

    def add_curve(name, knots, values, reference, reference_value):
        """Encode a handwritten polygonal curve exactly as ReLU hinges."""
        nonlocal intercept
        slopes = [
            (values[k + 1] - values[k]) / (knots[k + 1] - knots[k])
            for k in range(len(knots) - 1)
        ]
        add_linear(name, slopes[0], reference)
        intercept += (
            values[0] + slopes[0] * (reference - knots[0]) - reference_value
        )
        for k in range(1, len(knots) - 1):
            difference = slopes[k] - slopes[k - 1]
            if abs(difference) > 1e-12:
                add_hinge({name: 1.0}, -knots[k], difference)

    # BMI increases risk most through the overweight/moderately obese range.
    # The tails are flattened to limit effects of wasting, reverse causation,
    # unusual body composition, and self-report errors at extreme BMI.
    add_curve(
        "BMI",
        (12.0, 18.0, 22.0, 30.0, 40.0, 50.0, 60.0, 98.0),
        (-0.355, -0.355, -0.255, 0.425, 1.025, 1.375, 1.475, 1.475),
        reference=25.0,
        reference_value=0.0,
    )

    # Age is an ordinal category, not years. The late-life plateau/drop is
    # appropriate to prevalent diagnosed disease, including survivor effects.
    add_curve(
        "Age",
        tuple(range(1, 14)),
        (-1.40, -1.15, -0.87, -0.58, -0.28, 0.0, 0.24,
         0.45, 0.61, 0.73, 0.75, 0.68, 0.47),
        reference=6.0,
        reference_value=0.0,
    )

    # Fair and poor health carry substantial evidence of chronic disease.
    # The final increment is smaller because many other illnesses cause poor
    # health too. The effect is predictive, not a causal interpretation.
    add_curve(
        "GenHlth",
        (1.0, 2.0, 3.0, 4.0, 5.0),
        (-0.60, 0.0, 0.72, 1.23, 1.43),
        reference=2.0,
        reference_value=0.0,
    )

    for name, coefficient in (
        ("HighBP", 0.85),
        ("HighChol", 0.60),
        ("Smoker", 0.025),
        ("Stroke", 0.12),
        ("HeartDiseaseorAttack", 0.20),
        ("PhysActivity", -0.075),
        ("Fruits", -0.025),
        ("Veggies", -0.040),
        ("HvyAlcoholConsump", -0.55),
        ("NoDocbcCost", 0.02),
        ("DiffWalk", 0.18),
        ("Sex", 0.24),
    ):
        add_linear(name, coefficient)

    # Screening/coverage predict whether existing disease has been diagnosed.
    add_linear("CholCheck", 1.00, reference=1.0)
    add_linear("AnyHealthcare", 0.08, reference=1.0)
    add_linear("Education", -0.03, reference=5.0)
    add_linear("Income", -0.04, reference=6.0)

    # With general health and walking difficulty already included, days of
    # illness supply little diabetes-specific evidence. Use very small,
    # capped residual adjustments, not a second large general-health effect.
    add_linear("MentHlth", -0.0025)
    add_hinge({"MentHlth": 1.0}, -15.0, 0.0025)
    add_linear("PhysHlth", -0.003)
    add_hinge({"PhysHlth": 1.0}, -20.0, 0.003)

    # A small overlap correction for two correlated metabolic indicators.
    add_hinge({"HighBP": 1.0, "HighChol": 1.0}, -1.0, -0.10)

    # Hypertension is slightly more informative at younger ages. These
    # differences of hinges gate an age adjustment on the binary BP answer.
    # For BP=0 both pairs cancel exactly; BP=1 adds at most +0.125/-0.100.
    add_hinge({"Age": -1.0}, 6.0, 0.025)
    add_hinge({"Age": -1.0, "HighBP": -5.0}, 6.0, -0.025)
    add_hinge({"Age": 1.0}, -9.0, -0.025)
    add_hinge({"Age": 1.0, "HighBP": -4.0}, -9.0, 0.025)

    # The heavy-drinking coefficient is an observational survey assumption:
    # diagnosis can change drinking, and illness can select people out of the
    # current-heavy-drinker group. It does not mean alcohol prevents diabetes.
    positive = classes.index("diabetes")
    hidden_count = len(hidden_rows)
    if not 1 <= hidden_count <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    w2 = np.zeros((2, hidden_count), dtype=np.float64)
    w0[positive] = linear
    b[positive] = intercept
    w2[positive] = hidden_coefficients
    return {
        "W0": w0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
