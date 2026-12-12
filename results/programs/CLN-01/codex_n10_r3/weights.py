import numpy as np


def build(features, classes):
    """Hand-specified epidemiologic score; no data access or parameter fitting."""
    index = {name: i for i, name in enumerate(features)}
    if len(index) != len(features):
        raise ValueError('Feature names must be unique')
    if set(classes) != {'no_diabetes', 'diabetes'} or len(classes) != 2:
        raise ValueError('Expected the two diabetes outcome classes')

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -2.65
    hidden_weights, hidden_biases, hidden_outputs = [], [], []

    def term(name, weight, reference=0.0):
        nonlocal intercept
        linear[index[name]] += weight
        intercept -= weight * reference

    def hinge(name, knot, weight, reference=0.0):
        nonlocal intercept
        row = np.zeros(len(features), dtype=np.float64)
        row[index[name]] = 1.0
        hidden_weights.append(row)
        hidden_biases.append(-float(knot))
        hidden_outputs.append(float(weight))
        intercept -= weight * max(reference - knot, 0.0)

    def age_by_diagnosis(name, attenuation):
        # On Age=1..13 and diagnosis=0/1 this hidden unit is exactly
        # diagnosis * (Age - 1). Center its contribution at age group 8.
        row = np.zeros(len(features), dtype=np.float64)
        row[index['Age']] = 1.0
        row[index[name]] = 12.0
        hidden_weights.append(row)
        hidden_biases.append(-13.0)
        hidden_outputs.append(-attenuation)
        term(name, attenuation * 7.0)

    # Conditional associations: vascular diagnoses share metabolic risk.
    term('HighBP', 0.85)
    term('HighChol', 0.65)
    term('CholCheck', 1.10, 1.0)
    term('Smoker', 0.00)
    term('Stroke', 0.12)
    term('HeartDiseaseorAttack', 0.20)
    term('PhysActivity', -0.05, 1.0)
    term('Fruits', -0.03, 1.0)
    term('Veggies', -0.04, 1.0)
    # A cross-sectional association, not a causal benefit of alcohol.
    term('HvyAlcoholConsump', -0.65)
    term('AnyHealthcare', 0.08, 1.0)
    term('NoDocbcCost', 0.00)
    term('MentHlth', -0.003)
    term('PhysHlth', -0.004)
    term('DiffWalk', 0.12)
    term('Sex', 0.24)
    term('Education', -0.025, 5.0)
    term('Income', -0.045, 6.0)

    # Adiposity: increasing risk with diminishing increments at extreme BMI.
    hinge('BMI', 20.0, 0.10, 27.0)
    hinge('BMI', 30.0, -0.02, 27.0)
    hinge('BMI', 40.0, -0.04, 27.0)
    hinge('BMI', 55.0, -0.04, 27.0)

    # Age groups: rise through middle age, then flatten in older survivors.
    term('Age', 0.30, 8.0)
    hinge('Age', 8.0, -0.10, 8.0)
    hinge('Age', 10.0, -0.28, 8.0)

    # Self-rated health captures diagnosed disease and comorbidity; the
    # fair-to-poor increment is smaller than the excellent-to-good increment.
    term('GenHlth', 0.65, 3.0)
    hinge('GenHlth', 3.0, -0.20, 3.0)
    hinge('GenHlth', 4.0, -0.30, 3.0)

    # Hypertension and high cholesterol are less unusual in older adults;
    # an early diagnosis is a stronger marker of metabolic susceptibility.
    age_by_diagnosis('HighBP', 0.045)
    age_by_diagnosis('HighChol', 0.020)

    positive = classes.index('diabetes')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W0[positive] = linear
    b[positive] = intercept
    W1 = np.stack(hidden_weights)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_outputs)), dtype=np.float64)
    W2[positive] = hidden_outputs
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
