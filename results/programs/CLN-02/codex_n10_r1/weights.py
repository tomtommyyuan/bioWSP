import numpy as np


def build(features, classes):
    """Hand-specified, bounded physiological risk; no fitting or data access."""
    index = {name: i for i, name in enumerate(features)}
    positive = classes.index('sepsis')
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[positive] = -5.5
    rows, offsets, effects = [], [], []

    def ramp(name, normal, severe, effect):
        # effect * clip((value - normal)/(severe - normal), 0, 1).
        row = np.zeros(n)
        row[index[name]] = 1.0 / (severe - normal)
        offset = -normal / (severe - normal)
        rows.extend([row, row.copy()])
        offsets.extend([offset, offset - 1.0])
        effects.extend([effect, -effect])

    def measured(name, effect):
        b[positive] += effect
        W0[positive, index[name + '_missing']] -= effect

    ramp('HR', 80, 130, 1.20)
    ramp('Resp', 16, 30, 1.50)
    ramp('Temp', 37.0, 39.0, 3.00)
    ramp('Temp', 36.0, 34.0, 0.15)
    ramp('SBP', 110, 75, 0.30)
    ramp('MAP', 75, 50, 0.30)
    ramp('O2Sat', 96, 86, 0.20)
    ramp('FiO2', 0.30, 0.80, 0.20)
    ramp('BaseExcess', -2, -10, 0.15)
    ramp('HCO3', 22, 14, 0.10)
    ramp('pH', 7.35, 7.15, 0.10)
    ramp('PaCO2', 35, 25, 0.10)
    ramp('Lactate', 1.5, 5, 0.40)
    ramp('WBC', 9, 20, 0.80)
    ramp('WBC', 4, 1, 0.40)
    ramp('Platelets', 150, 50, 0.30)
    ramp('BUN', 18, 60, 0.30)
    ramp('Creatinine', 1.2, 3.5, 0.10)
    ramp('Bilirubin_total', 1.2, 6, 0.25)
    ramp('PTT', 40, 80, 0.15)
    ramp('Glucose', 140, 260, 0.15)
    ramp('Hgb', 11, 7, 0.10)
    ramp('Age', 40, 80, 0.10)
    ramp('HospAdmTime', 0, -120, 0.60)
    ramp('ICULOS', 1, 8, 1.20)
    ramp('ICULOS', 8, 24, 0.60)
    ramp('ICULOS', 24, 120, 2.00)
    ramp('ICULOS', 120, 336, 0.80)

    # A bounded bonus for a combination of inflammatory vital signs.
    row = np.zeros(n)
    row[index['Temp']] = 0.5
    row[index['HR']] = 1.0 / 80.0
    row[index['Resp']] = 1.0 / 20.0
    offset = -(37.0 + 90.0 / 40.0 + 20.0 / 10.0 + 0.5) / 2.0
    rows.extend([row, row.copy()])
    offsets.extend([offset, offset - 1.0])
    effects.extend([1.0, -1.0])

    measured('Temp', 0.25)
    measured('Lactate', 0.60)
    measured('WBC', 0.25)
    measured('Bilirubin_total', 0.15)
    measured('FiO2', 0.15)
    measured('pH', 0.20)
    W0[positive, index['Unit1']] = 0.20
    W0[positive, index['Unit2']] = -0.20

    W2 = np.zeros((len(classes), len(rows)))
    W2[positive] = effects
    return dict(W0=W0, b=b, W1=np.asarray(rows),
                b1=np.asarray(offsets), W2=W2)
