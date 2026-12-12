import numpy as np


# All ten profiles were specified before the first development evaluation.
# These are expert assumptions, not estimates from respondent records.
SELECTED_PROFILE = "bmi_emphasis"

AGE_KNOTS = tuple(range(1, 14))
AGE_BALANCED = (-1.65, -1.35, -1.05, -.75, -.45, -.20, 0., .20, .36, .48, .56, .58, .48)
AGE_STRONG = (-2., -1.65, -1.30, -.95, -.60, -.28, 0., .25, .45, .60, .68, .70, .60)
AGE_MILD = (-1.25, -1.02, -.80, -.58, -.36, -.17, 0., .14, .26, .35, .40, .40, .30)
BMI_KNOTS = (12., 20., 25., 30., 35., 40., 50., 60., 98.)
BMI_BALANCED = (-.40, -.40, 0., .40, .70, .95, 1.20, 1.25, 1.25)
BMI_STRONG = (-.50, -.50, 0., .55, .95, 1.25, 1.55, 1.60, 1.60)
BMI_MILD = (-.30, -.30, 0., .32, .57, .77, .97, 1., 1.)
HEALTH_KNOTS = (1., 2., 3., 4., 5.)
HEALTH_BALANCED = (-1.45, -.70, 0., .55, .70)
HEALTH_STRONG = (-1.75, -.85, 0., .65, .85)
HEALTH_MILD = (-1.20, -.58, 0., .45, .60)
HEALTH_DIAGNOSIS = (-1.65, -.78, 0., .52, .62)

BASE_COEFFICIENTS = {
    "HighBP": .75,
    "HighChol": .55,
    "CholCheck": 1.15,
    "Smoker": .02,
    "Stroke": .16,
    "HeartDiseaseorAttack": .20,
    "PhysActivity": -.08,
    "Fruits": -.03,
    "Veggies": -.04,
    # Association with reported diagnosis, not a causal benefit of alcohol.
    "HvyAlcoholConsump": -.75,
    "AnyHealthcare": .08,
    "NoDocbcCost": -.04,
    "MentHlth": -.003,
    "PhysHlth": -.006,
    "DiffWalk": .20,
    "Sex": .24,
    "Education": -.04,
    "Income": -.05,
}

PROFILES = {
    "linear_reference": {
        "linear": True,
        "coefficients": {"HighBP": .72, "MentHlth": -.004, "DiffWalk": .22},
    },
    "balanced_curves": {},
    "health_emphasis": {
        "age": AGE_MILD, "bmi": BMI_MILD, "health": HEALTH_STRONG,
        "coefficients": {"HighBP": .80, "HighChol": .60, "DiffWalk": .24},
    },
    "metabolic_emphasis": {
        "age": AGE_STRONG, "bmi": BMI_STRONG, "health": HEALTH_MILD,
        "coefficients": {"HighBP": .80, "HighChol": .50, "DiffWalk": .15},
    },
    "age_emphasis": {"age": AGE_STRONG},
    "bmi_emphasis": {"bmi": BMI_STRONG},
    "reported_diagnosis": {
        "health": HEALTH_DIAGNOSIS,
        "coefficients": {
            "CholCheck": 1.40, "AnyHealthcare": .18, "NoDocbcCost": -.08,
            "HvyAlcoholConsump": -.95, "PhysHlth": -.009, "MentHlth": -.006,
            "Stroke": .10, "HeartDiseaseorAttack": .15,
            "PhysActivity": -.05, "Fruits": 0., "Veggies": -.02,
            "Smoker": 0., "Education": -.02, "Income": -.055,
        },
    },
    "core_signals": {
        "coefficients": {
            "Smoker": 0., "Stroke": .08, "HeartDiseaseorAttack": .12,
            "PhysActivity": -.04, "Fruits": 0., "Veggies": 0.,
            "AnyHealthcare": 0., "NoDocbcCost": 0., "MentHlth": 0.,
            "PhysHlth": 0., "DiffWalk": .12, "Education": -.02,
            "Income": -.03, "HvyAlcoholConsump": -.60,
        },
    },
    "age_interactions": {"interactions": True},
    "expert_blend": {
        "blend": ("balanced_curves", "health_emphasis", "metabolic_emphasis",
                  "reported_diagnosis", "age_interactions"),
    },
}


def _profile_spec(name):
    """Resolve only predeclared assumptions; no data-dependent calculations."""
    profile = PROFILES[name]
    if "blend" in profile:
        specs = [_profile_spec(member) for member in profile["blend"]]
        return {
            "age": np.mean([p["age"] for p in specs], axis=0),
            "bmi": np.mean([p["bmi"] for p in specs], axis=0),
            "health": np.mean([p["health"] for p in specs], axis=0),
            "coefficients": {
                feature: float(np.mean([p["coefficients"][feature] for p in specs]))
                for feature in BASE_COEFFICIENTS
            },
            "interaction_scale": 1. / len(specs),
            "linear": False,
        }
    coefficients = dict(BASE_COEFFICIENTS)
    coefficients.update(profile.get("coefficients", {}))
    return {
        "age": profile.get("age", AGE_BALANCED),
        "bmi": profile.get("bmi", BMI_BALANCED),
        "health": profile.get("health", HEALTH_BALANCED),
        "coefficients": coefficients,
        "interaction_scale": float(profile.get("interactions", False)),
        "linear": profile.get("linear", False),
    }


def build_profile(features, classes, name):
    """Compile hand-written log-odds contributions into the required arrays."""
    index = {feature: j for j, feature in enumerate(features)}
    if len(index) != 21 or set(index) != set(BASE_COEFFICIENTS) | {"Age", "BMI", "GenHlth"}:
        raise ValueError("Expected the 21 named BRFSS features")
    if len(classes) != 2 or set(classes) != {"no_diabetes", "diabetes"}:
        raise ValueError("Expected no_diabetes and diabetes classes")

    spec = _profile_spec(name)
    linear = np.zeros(len(features), dtype=np.float64)
    # Reference: active, insured woman, BMI 25, age 50-54, good health,
    # some college, income $35-50k, checked cholesterol, no diagnoses.
    # This intercept is a rough prior, not a calibrated probability estimate.
    intercept = -3.25
    centers = {"CholCheck": 1., "PhysActivity": 1., "Fruits": 1.,
               "Veggies": 1., "AnyHealthcare": 1., "Education": 5., "Income": 6.}
    for feature, coefficient in spec["coefficients"].items():
        linear[index[feature]] = coefficient
        intercept -= coefficient * centers.get(feature, 0.)

    hidden_rows, hidden_biases, hidden_weights = [], [], []

    def hinge(terms, threshold, coefficient):
        if abs(coefficient) < 1.e-12:
            return
        row = np.zeros(len(features), dtype=np.float64)
        for feature, multiplier in terms.items():
            row[index[feature]] = multiplier
        hidden_rows.append(row)
        hidden_biases.append(-float(threshold))
        hidden_weights.append(float(coefficient))

    def curve(feature, knots, values):
        nonlocal intercept
        slopes = np.diff(np.asarray(values, dtype=np.float64)) / np.diff(knots)
        linear[index[feature]] += slopes[0]
        intercept += values[0] - slopes[0] * knots[0]
        for knot, change in zip(knots[1:-1], np.diff(slopes)):
            hinge({feature: 1.}, knot, change)

    if spec["linear"]:
        for feature, coefficient, center in (("Age", .14, 7.),
                                              ("BMI", .07, 25.),
                                              ("GenHlth", .58, 3.)):
            linear[index[feature]] = coefficient
            intercept -= coefficient * center
    else:
        curve("Age", AGE_KNOTS, spec["age"])
        curve("BMI", BMI_KNOTS, spec["bmi"])
        curve("GenHlth", HEALTH_KNOTS, spec["health"])

    interaction_scale = spec["interaction_scale"]
    if interaction_scale:
        # Diagnosed hypertension/cholesterol are somewhat less discriminating
        # in older adults, where both are common. Binary gating is exact on
        # valid age codes, using (Age-1)-relu(Age-1-12*indicator).
        for feature, strength in (("HighBP", -.025), ("HighChol", -.015)):
            coefficient = strength * interaction_scale
            linear[index["Age"]] += coefficient
            linear[index[feature]] -= 6. * coefficient
            intercept -= coefficient
            hinge({"Age": 1., feature: -12.}, 1., -coefficient)
        # Two correlated cardiometabolic diagnoses carry overlapping evidence.
        hinge({"HighBP": 1., "HighChol": 1.}, 1., -.10 * interaction_scale)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = classes.index("diabetes")
    W0[positive] = linear
    b[positive] = intercept
    result = {"W0": W0, "b": b}
    if hidden_rows:
        W1 = np.asarray(hidden_rows, dtype=np.float64)
        W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
        W2[positive] = hidden_weights
        result.update(W1=W1, b1=np.asarray(hidden_biases, dtype=np.float64), W2=W2)
    return result


def build(features, classes):
    """Return deterministic NumPy weights without any I/O or fitting."""
    return build_profile(features, classes, SELECTED_PROFILE)
