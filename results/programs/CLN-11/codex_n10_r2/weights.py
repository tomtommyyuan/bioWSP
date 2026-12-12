import numpy as np


def build(features, classes):
    """Hand-specified antepartum risk score; no learned parameters."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('nicu')
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[positive] = -2.4
    rows, offsets, effects = [], [], []

    def linear(name, coefficient):
        w0[positive, idx[name]] += coefficient

    def hinge(name, threshold, coefficient, direction=1.0):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = direction
        # Missing measurements are stated states, not measured median values.
        missing = 'missing__' + name
        if missing in idx:
            row[idx[missing]] = -100.0
        rows.append(row)
        offsets.append(-direction * threshold)
        effects.append(coefficient)

    # Approximate log odds ratios for established prepregnancy disease,
    # divided by the standardized distance from no to yes in TASK.md.
    linear('RF_PDIAB', np.log(3.0) / 9.48)
    linear('RF_PHYPE', np.log(3.5) / 5.97)

    # Maternal age: modest young-age risk and progressively greater risk
    # above the early thirties. Knots are on the supplied standardized scale.
    hinge('MAGER', -0.35, 0.00, -1.0)
    hinge('MAGER', -1.60, 0.12, -1.0)
    hinge('MAGER', 0.00, 0.18)
    hinge('MAGER', 0.95, 0.24)
    hinge('MAGER', 1.85, 0.16)

    # BMI: low weight and obesity can each increase neonatal risk.
    hinge('BMI', -0.95, 0.45, -1.0)
    hinge('BMI', -0.65, 0.15)
    hinge('BMI', 0.45, 0.15)
    hinge('BMI', 3.10, -0.08)

    # First birth versus one prior live birth; renewed risk at high parity.
    hinge('PRIORLIVE', -0.10, 0.48, -1.0)
    hinge('PRIORLIVE', 1.40, 0.08)
    hinge('PRIORLIVE', 2.90, 0.06)

    # Older first-time mothers can have additional risk (for example,
    # assisted conception); a prior live birth switches this term off.
    row = np.zeros(len(features), dtype=np.float64)
    row[idx['MAGER']] = 1.0
    row[idx['PRIORLIVE']] = -8.0
    row[idx['missing__PRIORLIVE']] = -100.0
    rows.append(row)
    offsets.append(-0.95 - 8.0 * 0.85)
    effects.append(0.25)

    # High parity at a young age can signal closely spaced pregnancies.
    row = np.zeros(len(features), dtype=np.float64)
    row[idx['PRIORLIVE']] = 1.0
    row[idx['MAGER']] = -0.7
    row[idx['missing__PRIORLIVE']] = -100.0
    rows.append(row)
    offsets.append(-1.4)
    effects.append(0.10)

    # Previous loss is a recurrence signal with diminishing increments.
    hinge('PRIORDEAD', -0.08, np.log(1.8) / 5.90)
    hinge('PRIORDEAD', 5.82, -0.045)
    hinge('PRIORTERM', -0.48, 0.13)
    hinge('PRIORTERM', 2.40, -0.075)

    # Loss history before the first live birth can reflect persistent
    # reproductive risk. Bound the additional contribution at 0.36.
    for threshold, effect in ((0.0, 0.12), (3.0, -0.12)):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx['PRIORTERM']] = 1.0
        row[idx['PRIORLIVE']] = -8.0
        row[idx['missing__PRIORTERM']] = -100.0
        row[idx['missing__PRIORLIVE']] = -100.0
        rows.append(row)
        offsets.append(0.48 - 8.0 * 0.85 - threshold)
        effects.append(effect)

    linear('missing__BMI', 0.80)
    for name in ('PRIORLIVE', 'PRIORDEAD', 'PRIORTERM'):
        linear('missing__' + name, 0.15)
    for name in ('RF_PDIAB', 'RF_PHYPE'):
        linear('missing__' + name, 0.15)

    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = effects
    return {'W0': w0, 'b': bias, 'W1': np.asarray(rows),
            'b1': np.asarray(offsets), 'W2': w2}
