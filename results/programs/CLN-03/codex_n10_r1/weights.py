import numpy as np


def build(features, classes):
    """Hand-specified, bounded clinical severity terms; no learned parameters."""
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index('in_hospital_death')
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[death] = -4.4
    rows, biases, coefficients = [], [], []

    def linear(name, coefficient):
        W0[death, idx[name]] += coefficient

    def ramp(terms, start, end, penalty):
        # penalty * clip((sum(terms*x) - start)/(end-start), 0, 1).
        # Reversing start/end describes a deficit instead of an excess.
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (end - start)
        offset = -start / (end - start)
        rows.extend((row, row.copy()))
        biases.extend((offset, offset - 1.0))
        coefficients.extend((penalty, -penalty))

    def level(name, low, high, penalty, minimum=0.0, maximum=0.0, last=1.0):
        ramp({name + '_min': minimum, name + '_max': maximum,
              name + '_last': last}, low, high, penalty)

    # Age and ICU indication provide a prior; postoperative ventilation and
    # transient sedation are common in cardiac surgical recovery.
    ramp({'Age': 1.0}, 20.0, 90.0, 2.80)
    linear('ICUType_CSRU', -1.80)
    linear('ICUType_MICU', 0.20)
    linear('ICUType_CCU', -0.10)
    linear('MechVent_max', 0.40)

    # Best and final consciousness temper a transient, sedated minimum.
    level('GCS', 15.0, 3.0, 4.2, minimum=0.00, maximum=0.40, last=0.60)

    # Renal, hepatic, nutritional and hematological organ dysfunction.
    level('BUN', 20.0, 100.0, 2.00, minimum=0.20, maximum=0.20, last=0.60)
    level('Creatinine', 1.3, 5.0, 0.35, minimum=0.20, maximum=0.20, last=0.60)
    level('Bilirubin', 2.0, 12.0, 1.00, maximum=0.30, last=0.70)
    level('Albumin', 3.5, 1.5, 1.00, minimum=0.30, last=0.70)
    level('Platelets', 150.0, 30.0, 0.80, minimum=0.30, last=0.70)

    # A low last pressure is more credible than an isolated extreme.
    level('HR', 100.0, 155.0, 0.70, maximum=0.40, last=0.60)
    level('HR', 55.0, 35.0, 0.35)
    level('SysABP', 100.0, 60.0, 0.85, minimum=0.20, last=0.80)
    level('NISysABP', 100.0, 60.0, 0.85, minimum=0.20, last=0.80)

    # Oxygen support plus a cautious affine proxy for P/F below 200.
    level('FiO2', 0.35, 1.0, 0.80, minimum=0.50, last=0.50)
    ramp({'FiO2_last': 200.0, 'PaO2_last': -1.0}, 0.0, 150.0, 0.60)
    level('pH', 7.32, 7.05, 1.05, minimum=0.30, last=0.70)
    level('HCO3', 22.0, 10.0, 0.65, minimum=0.30, last=0.70)
    level('Lactate', 2.0, 10.0, 0.50, maximum=1.0, last=0.0)
    level('Lactate', 2.0, 8.0, 1.00)
    level('Lactate', 2.0, 6.0, 0.60, minimum=1.0, last=0.0)

    # Lesser metabolic/vital derangements receive smaller bounded effects.
    level('Temp', 36.0, 33.0, 0.70, minimum=0.30, last=0.70)
    level('Temp', 38.5, 41.0, 0.15, maximum=0.40, last=0.60)
    level('Na', 132.0, 120.0, 0.50, minimum=0.30, last=0.70)
    level('Na', 146.0, 160.0, 0.50, maximum=0.30, last=0.70)
    level('WBC', 15.0, 40.0, 0.35, maximum=0.30, last=0.70)
    level('WBC', 3.0, 0.5, 0.50, minimum=0.50, last=0.50)
    level('Glucose', 60.0, 30.0, 0.30, minimum=1.0, last=0.0)
    level('K', 3.0, 2.0, 0.20, minimum=0.70, last=0.30)
    level('K', 5.5, 7.0, 0.30, maximum=0.70, last=0.30)
    level('HCT', 28.0, 18.0, 0.25, minimum=0.30, last=0.70)
    level('RespRate', 24.0, 40.0, 0.70, maximum=0.30, last=0.70)
    level('RespRate', 9.0, 4.0, 0.40)
    # Urine is per entry: weak evidence only, never interpreted as a rate.
    level('Urine', 30.0, 0.0, 0.30)
    ramp({'Urine_max': 1.0, 'Urine_missing': 150.0}, 150.0, 0.0, 0.80)

    # Not ordering selected tests can weakly indicate lower clinical concern.
    linear('Lactate_missing', -0.20)
    linear('Bilirubin_missing', -0.10)
    linear('Albumin_missing', -0.10)
    linear('SysABP_missing', -0.10)

    W1 = np.asarray(rows)
    b1 = np.asarray(biases)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[death] = coefficients
    assert 1 <= len(rows) <= 64
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
