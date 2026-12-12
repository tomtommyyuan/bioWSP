import numpy as np


def build(features, classes):
    """Build a deterministic, hand-specified survey diabetes risk score.

    Coefficients are judgments about conditional associations with *reported*
    diabetes/prediabetes, not fitted estimates or causal treatment effects.
    All construction uses only the supplied names and the constants below.
    """
    features = list(features)
    classes = list(classes)
    expected = {
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
        "Income",
    }
    if len(features) != 21 or set(features) != expected:
        raise ValueError("Expected the 21 named BRFSS health-survey features")
    if len(classes) != 2 or set(classes) != {"no_diabetes", "diabetes"}:
        raise ValueError("Expected no_diabetes and diabetes classes")

    index = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    # Reference: female, age 50-54, BMI 25, good general health, screened,
    # insured, active, daily fruit/vegetables, education 5, income 5, and
    # none of the listed diagnoses. This intercept is not calibrated.
    intercept = -2.80

    # (Feature, coefficient, reference value). Avoid counting correlated
    # complications and lifestyle indicators as independent major risks.
    terms = (
        ("HighBP",                 0.750, 0.0),
        ("HighChol",               0.550, 0.0),
        ("CholCheck",              0.950, 1.0),
        ("Smoker",                 0.020, 0.0),
        ("Stroke",                 0.120, 0.0),
        ("HeartDiseaseorAttack",   0.180, 0.0),
        ("PhysActivity",          -0.100, 1.0),
        ("Fruits",                -0.025, 1.0),
        ("Veggies",               -0.045, 1.0),
        ("HvyAlcoholConsump",     -0.600, 0.0),
        ("AnyHealthcare",          0.120, 1.0),
        ("NoDocbcCost",            0.020, 0.0),
        ("MentHlth",              -0.003, 0.0),
        ("PhysHlth",              -0.002, 0.0),
        ("DiffWalk",               0.180, 0.0),
        ("Sex",                    0.240, 0.0),
        ("Education",             -0.035, 5.0),
        ("Income",                -0.045, 5.0),
    )
    for name, coefficient, reference in terms:
        linear[index[name]] += coefficient
        intercept -= coefficient * reference

    hidden_rows = []
    hidden_biases = []
    hidden_effects = []

    def hinge(name, knot, effect):
        if abs(effect) < 1e-12:
            return
        row = np.zeros(len(features), dtype=np.float64)
        row[index[name]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-float(knot))
        hidden_effects.append(float(effect))

    def spline(name, knots, values):
        """Encode linear interpolation, constant beyond the endpoint knots."""
        nonlocal intercept
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        intercept += float(values[0])
        hinge(name, knots[0], slopes[0])
        for i in range(1, len(knots) - 1):
            hinge(name, knots[i], slopes[i] - slopes[i - 1])
        hinge(name, knots[-1], -slopes[-1])

    # Adiposity: greatest incremental signal around overweight and moderate
    # obesity, diminishing increments at high BMI, and a lean-risk floor.
    spline(
        "BMI",
        (12.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 98.0),
        (-0.45, -0.45, 0.0, 0.475, 0.85, 1.10, 1.35, 1.45, 1.526),
    )

    # Codes are age bands, not years. Risk rises through middle age, then
    # levels off, with modest attenuation in the oldest surviving adults.
    spline(
        "Age",
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
        (-1.35, -1.13, -0.90, -0.65, -0.41, -0.19, 0.0,
         0.17, 0.30, 0.39, 0.44, 0.43, 0.34),
    )

    # General health reflects existing illness as well as upstream risk.
    # Poor versus fair health is less diabetes-specific than earlier steps.
    spline(
        "GenHlth",
        (1, 2, 3, 4, 5),
        (-1.12, -0.62, 0.0, 0.51, 0.70),
    )

    # Symmetric logits make the diabetes-minus-no_diabetes score exactly
    # the additive function above, independent of the supplied name order.
    direction = np.array(
        [0.5 if name == "diabetes" else -0.5 for name in classes],
        dtype=np.float64,
    )
    return {
        "W0": direction[:, None] * linear[None, :],
        "b": direction * intercept,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": direction[:, None] * np.asarray(hidden_effects)[None, :],
    }
