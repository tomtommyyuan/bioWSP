import numpy as np


def build(features, classes):
    """Hand-specified antepartum risk score; no data access or fitting."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('ventilated_over_6h')
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[positive] = -4.2
    rows, biases, effects = [], [], []

    def linear(name, weight):
        w0[positive, idx[name]] += weight

    def hinge(name, threshold, effect, direction=1.0):
        row = np.zeros(n, dtype=np.float64)
        row[idx[name]] = direction
        rows.append(row)
        biases.append(-direction * threshold)
        effects.append(effect)

    def capped_rise(name, start, stop, slope):
        hinge(name, start, slope)
        hinge(name, stop, -slope)

    # Standardized binary jumps are 9.48 for diabetes and 5.97 for HTN.
    linear('RF_PDIAB', 1.0 / 9.48)
    linear('RF_PHYPE', 1.35 / 5.97)

    # Underweight and obesity carry risk through different pathways.
    linear('BMI', 0.18)
    hinge('BMI', -0.70, 0.42, direction=-1.0)

    # A first prior loss matters more than additional losses; cap tails.
    capped_rise('PRIORDEAD', -0.08, 5.82, 0.70 / 5.90)
    capped_rise('PRIORDEAD', 5.82, 17.62, 0.15 / 5.90)
    capped_rise('PRIORTERM', -0.48, 0.6075, 0.18 / 1.0875)
    capped_rise('PRIORTERM', 0.6075, 3.87, 0.10 / 1.0875)

    # Missingness is explicit: imputed medians are not measurements.
    linear('missing__BMI', 0.35)
    linear('missing__PRIORLIVE', 0.25)
    linear('missing__PRIORDEAD', 0.25)
    linear('missing__PRIORTERM', 0.25)
    linear('missing__RF_PDIAB', 0.15)
    linear('missing__RF_PHYPE', 0.15)

    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = effects
    return {'W0': w0, 'b': b, 'W1': np.array(rows),
            'b1': np.array(biases), 'W2': w2}
