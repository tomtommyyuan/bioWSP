"""Hand-specified antepartum risk score; no estimation or training."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('ventilated_over_6h')
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    b[positive] = -4.2
    hidden, offsets, effects = [], [], []

    def linear(name, effect):
        w0[positive, idx[name]] += effect

    def hinge(terms, offset, effect):
        row = np.zeros(len(features), dtype=float)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(offset)
        effects.append(effect)

    # Approximate log relative risks for a change from absent to present.
    linear('RF_PDIAB', 1.30 / 9.48)
    linear('RF_PHYPE', 1.50 / 5.97)

    # Increasing age can add risk beyond the reported chronic conditions.
    linear('MAGER', 0.12)
    hinge({'MAGER': 1.0}, -1.5, 0.12)

    # Underweight and obesity contribute through different pathways.
    linear('BMI', 0.20)
    hinge({'BMI': -1.0}, -0.6, 0.50)

    # First births and high parity both have elevated prematurity risk.
    hinge({'PRIORLIVE': -1.0}, -0.10, 0.20 / 0.75)
    hinge({'PRIORLIVE': 1.0}, -0.65, 0.15 / 0.75)
    hinge({'PRIORLIVE': 1.0}, -3.65, -0.15 / 0.75)

    # Previous loss is informative, but extreme counts should not dominate.
    hinge({'PRIORDEAD': 1.0}, 0.08, 0.70 / 5.90)
    hinge({'PRIORDEAD': 1.0}, -11.72, -0.70 / 5.90)
    hinge({'PRIORTERM': 1.0}, 0.48, 0.25 / 1.45)
    hinge({'PRIORTERM': 1.0}, -3.87, -0.25 / 1.45)

    # Missingness is explicit; correlated missing fields share one increment.
    linear('missing__BMI', 1.0)
    history_missing = {name: 1.0 for name in (
        'missing__PRIORLIVE', 'missing__PRIORDEAD', 'missing__PRIORTERM')}
    for name in history_missing:
        linear(name, 0.8)
    hinge(history_missing, -1.0, -0.8)
    disease_missing = {'missing__RF_PDIAB': 1.0, 'missing__RF_PHYPE': 1.0}
    for name in disease_missing:
        linear(name, 0.5)
    hinge(disease_missing, -1.0, -0.5)

    w2 = np.zeros((len(classes), len(hidden)), dtype=float)
    w2[positive] = effects
    return {'W0': w0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': w2}
