import numpy as np


def build(features, classes):
    """Hand-specified, bounded ICU severity score; no learned parameters."""
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -3.65
    rows, biases, outputs = [], [], []

    def direct(name, weight):
        linear[idx[name]] += weight

    def bounded(terms, threshold, width, points, low=False):
        # points * clip((value-threshold)/width, 0, 1), with the
        # direction reversed for low values. Two ReLUs give an exact cap.
        row = np.zeros(n, dtype=np.float64)
        direction = -1.0 if low else 1.0
        for name, weight in terms.items():
            row[idx[name]] = direction * weight / width
        bias = -direction * threshold / width
        rows.extend((row, row.copy()))
        biases.extend((bias, bias - 1.0))
        outputs.extend((points, -points))

    def measure(name, summary, threshold, width, points, low=False):
        bounded({name + '_' + stat: weight for stat, weight in summary.items()},
                threshold, width, points, low)

    high = {'last': 1.0}
    low = {'last': 1.0}

    # Age and admission case mix. Cardiac surgical recovery commonly involves
    # temporary ventilation and sedation in otherwise recovering patients.
    direct('Age', 0.040)
    intercept -= 60.0 * 0.040
    direct('ICUType_CSRU', -1.05)
    direct('ICUType_MICU', 0.20)
    direct('ICUType_SICU', 0.05)
    direct('MechVent_max', 0.28)
    direct('Lactate_missing', -0.12)
    direct('Bilirubin_missing', -0.08)
    direct('Albumin_missing', -0.05)

    # Neurologic recovery, nitrogen retention, and perfusion/metabolic failure.
    # Cardiac-surgery sedation can lower GCS without primary brain failure.
    bounded({'GCS_last': 1.0, 'ICUType_CSRU': 6.0},
            15, 12, 3.00, True)
    measure('GCS', {'max': 1.0}, 14, 11, 1.00, True)
    measure('BUN', high, 18, 42, 1.70)
    measure('BUN', high, 60, 60, 0.40)
    measure('Lactate', high, 1.8, 6.2, 1.80)
    measure('pH', low, 7.35, 0.30, 1.00, True)
    measure('HCO3', low, 23, 11, 0.50, True)
    measure('Platelets', low, 150, 130, 0.95, True)
    measure('Bilirubin', high, 1.2, 4.8, 1.00)
    measure('Albumin', low, 3.5, 2.0, 1.00, True)
    measure('Creatinine', high, 1.3, 3.7, 0.30)

    # Two methods of pressure measurement contribute modestly, limiting the
    # effect of duplicated readings and of a single spurious low minimum.
    measure('HR', high, 100, 60, 0.75)
    measure('HR', low, 55, 25, 0.50, True)
    measure('MAP', low, 65, 30, 0.80, True)
    measure('NIMAP', low, 65, 30, 0.80, True)
    measure('SysABP', low, 90, 40, 0.45, True)
    measure('NISysABP', low, 90, 40, 0.45, True)
    measure('RespRate', high, 24, 16, 0.80)
    measure('RespRate', low, 10, 7, 0.50, True)
    measure('Temp', low, 36, 3, 0.70, True)
    measure('Temp', high, 38.5, 2.5, 0.45)
    measure('WBC', high, 14, 26, 0.60)
    measure('WBC', low, 4, 3, 0.55, True)
    measure('Na', high, 145, 15, 0.65)
    measure('Na', low, 130, 15, 0.50, True)
    measure('K', high, 5, 2, 0.45)
    measure('K', low, 3.3, 1.0, 0.30, True)

    # An affine oxygenation deficit approximates the P/F < 200 boundary.
    # The extrema are not paired because their timestamps are unavailable.
    bounded({'FiO2_last': 200, 'PaO2_last': -1}, 0, 100, 0.85)
    measure('FiO2', {'last': 1.0}, 0.30, 0.60, 0.70)
    measure('SaO2', {'last': 1.0}, 93, 18, 0.70, True)
    # Urine is per charted entry, so it receives only a small contribution.
    measure('Urine', {'max': 0.35, 'last': 0.65}, 50, 50, 0.50, True)
    measure('Glucose', high, 180, 220, 0.25)

    death = classes.index('in_hospital_death')
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W0[death] = linear
    b[death] = intercept
    W2[death] = outputs
    return {'W0': W0, 'b': b, 'W1': np.stack(rows),
            'b1': np.asarray(biases), 'W2': W2}
