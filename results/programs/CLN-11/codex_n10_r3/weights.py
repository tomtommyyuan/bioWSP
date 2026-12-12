import numpy as np


def build(features, classes):
    """Hand-specified antepartum risk score; no fitted parameters."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('nicu')
    negative = classes.index('no_nicu')
    if len(features) != 13 or len(classes) != 2 or positive == negative:
        raise ValueError('Unexpected input or class schema')

    linear = np.zeros(len(features), dtype=float)
    intercept = -2.65
    hidden, biases, effects = [], [], []

    def hinge(name, threshold, slope, direction=1.0):
        row = np.zeros(len(features), dtype=float)
        row[idx[name]] = direction
        hidden.append(row)
        biases.append(-direction * threshold)
        effects.append(slope)

    # A unit indicator spans the two standardized values in TASK.md.
    for name, absent, span, effect in (
        ('RF_PDIAB', -0.11, 9.48, 1.40),
        ('RF_PHYPE', -0.17, 5.97, 1.50),
    ):
        linear[idx[name]] = effect / span
        intercept -= absent * effect / span

    # Age has a shallow U-shaped association, steepening at older ages.
    hinge('MAGER', -0.30, 0.15, -1.0)
    hinge('MAGER', 0.40, 0.12)
    hinge('MAGER', 0.95, 0.16)
    hinge('MAGER', 1.80, 0.12)

    # Both underweight and obesity carry risk; obesity has increasing slopes.
    hinge('BMI', -1.05, 0.35, -1.0)
    hinge('BMI', -0.40, 0.15)
    hinge('BMI', 0.40, 0.07)
    hinge('BMI', 1.90, 0.05)

    # First births and very high parity have higher risk than moderate parity.
    hinge('PRIORLIVE', -0.10, 0.20 / 0.75, -1.0)
    hinge('PRIORLIVE', 1.40, 0.08 / 0.75)
    hinge('PRIORLIVE', 3.64, -0.08 / 0.75)

    # A modest additional effect for older mothers with no prior live births.
    # One prior birth moves both hinges beyond the plausible age range.
    for age_threshold, effect in ((0.95, 0.25), (1.95, -0.25)):
        row = np.zeros(len(features), dtype=float)
        row[idx['MAGER']] = 1.0
        row[idx['PRIORLIVE']] = -8.0
        hidden.append(row)
        biases.append(-age_threshold - 8.0 * 0.85)
        effects.append(effect)

    # Saturate sparse histories so extreme counts cannot dominate the score.
    hinge('PRIORDEAD', -0.08, 0.85 / 5.90)
    hinge('PRIORDEAD', 5.82, -0.55 / 5.90)
    hinge('PRIORDEAD', 11.72, -0.30 / 5.90)
    hinge('PRIORTERM', -0.48, 0.25 / 1.45)
    hinge('PRIORTERM', 2.42, -0.15 / 1.45)
    hinge('PRIORTERM', 5.32, -0.10 / 1.45)

    # Unknown fields are separate states, not measured values.
    for name, effect in (
        ('missing__BMI', 0.80),
        ('missing__PRIORLIVE', 0.30),
        ('missing__PRIORDEAD', 0.20),
        ('missing__PRIORTERM', 0.20),
        ('missing__RF_PDIAB', 0.25),
        ('missing__RF_PHYPE', 0.25),
    ):
        linear[idx[name]] = effect

    w0 = np.zeros((len(classes), len(features)), dtype=float)
    w0[positive] = linear
    b = np.zeros(len(classes), dtype=float)
    b[positive] = intercept
    w2 = np.zeros((len(classes), len(hidden)), dtype=float)
    w2[positive] = effects
    return {'W0': w0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(biases), 'W2': w2}
