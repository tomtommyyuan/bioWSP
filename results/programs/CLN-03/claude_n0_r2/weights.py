import numpy as np

# Hand-set severity-of-illness score (SAPS/APACHE-like) for in-hospital mortality,
# PhysioNet/CinC 2012. Nothing is fitted: every number below is a clinical prior,
# expressed in log-odds of death.

# value used by the data when a series was never recorded (from TASK.md)
FILL = {
    'Albumin': 4.0, 'ALP': 70, 'ALT': 25, 'AST': 25, 'Bilirubin': 0.7, 'BUN': 14,
    'Cholesterol': 180, 'Creatinine': 0.9, 'DiasABP': 70, 'FiO2': 0.21, 'GCS': 15,
    'Glucose': 100, 'HCO3': 24, 'HCT': 42, 'HR': 80, 'K': 4.2, 'Lactate': 1.0,
    'Mg': 2.0, 'MAP': 85, 'MechVent': 0, 'Na': 140, 'NIDiasABP': 70, 'NIMAP': 85,
    'NISysABP': 120, 'PaCO2': 40, 'PaO2': 95, 'pH': 7.4, 'Platelets': 250,
    'RespRate': 16, 'SaO2': 97, 'SysABP': 120, 'Temp': 37.0, 'TroponinI': 0.01,
    'TroponinT': 0.01, 'Urine': 60, 'WBC': 7.5, 'Weight': 80,
}

# Hinge terms: (feature, direction, threshold, slope [logit per unit], cap)
#   direction 'up'  : slope * clip(x - threshold, 0, cap - threshold)
#   direction 'down': slope * clip(threshold - x, 0, threshold - cap)
#   cap None -> no saturation (only one hidden unit).
# Caps limit the influence of recording outliers and of extreme values.
HINGES = [
    # renal
    ('BUN_last',        'up',   20.0,  0.020,  70.0),   # max +1.0
    ('BUN_max',         'up',   25.0,  0.006,  100.0),  # max +0.45
    ('Creatinine_max',  'up',   1.5,   0.08,   6.0),    # max +0.36
    ('Urine_max',       'down', 200.0, 0.004,  None),   # oliguria, max +0.8
    ('Urine_last',      'down', 40.0,  0.010,  None),   # anuria at 48 h, max +0.4
    # perfusion / acid-base
    ('Lactate_max',     'up',   2.0,   0.10,   12.0),   # max +1.0
    ('Lactate_last',    'up',   2.0,   0.15,   10.0),   # max +1.2
    ('HCO3_min',        'down', 22.0,  0.04,   None),
    ('HCO3_last',       'down', 22.0,  0.03,   None),
    ('pH_min',          'down', 7.33,  2.5,    6.9),    # max +1.1
    # circulation
    ('HR_max',          'up',   110.0, 0.008,  180.0),  # max +0.56
    ('HR_last',         'up',   95.0,  0.012,  150.0),  # max +0.66
    ('SysABP_last',     'down', 100.0, 0.015,  60.0),   # max +0.6
    ('NISysABP_last',   'down', 100.0, 0.015,  60.0),   # max +0.6
    ('MAP_min',         'down', 55.0,  0.008,  25.0),   # small: min BP has line artefacts
    ('NIMAP_min',       'down', 55.0,  0.010,  30.0),
    # respiratory
    ('FiO2_last',       'up',   0.40,  1.4,    1.0),    # max +0.84
    ('FiO2_max',        'up',   0.60,  0.5,    1.0),    # max +0.2
    ('PaO2_min',        'down', 70.0,  0.010,  None),   # max +0.7
    ('RespRate_max',    'up',   28.0,  0.025,  50.0),   # max +0.55
    ('RespRate_last',   'up',   24.0,  0.03,   40.0),   # max +0.48
    # haematology / inflammation
    ('Platelets_min',   'down', 120.0, 0.006,  None),   # max +0.72
    ('WBC_max',         'up',   12.0,  0.025,  40.0),   # max +0.7
    ('WBC_min',         'down', 4.0,   0.15,   None),   # max +0.6
    ('HCT_min',         'down', 27.0,  0.02,   None),   # max +0.54
    ('Temp_min',        'down', 36.0,  0.25,   33.5),   # hypothermia, max +0.63
    # liver / nutrition
    ('Bilirubin_max',   'up',   1.2,   0.10,   15.0),   # max +1.38
    ('AST_max',         'up',   100.0, 0.0008, 1000.0), # shock liver, max +0.72
    ('Albumin_min',     'down', 3.4,   0.45,   1.2),    # max +1.0
    # electrolytes / glucose
    ('Na_min',          'down', 134.0, 0.04,   None),   # ~+0.6 at 120
    ('Na_max',          'up',   146.0, 0.07,   165.0),  # max +1.33
    ('K_max',           'up',   5.3,   0.25,   8.0),    # max +0.68
    ('Glucose_min',     'down', 70.0,  0.015,  None),   # hypoglycaemia, max +1.05
    # cardiac injury
    ('TroponinT_max',   'up',   0.10,  0.30,   2.0),    # max +0.57
    ('TroponinI_max',   'up',   2.0,   0.03,   20.0),   # max +0.54
    # descriptors
    ('Age',             'up',   75.0,  0.02,   95.0),   # extra risk in the very old
    ('AdmissionWeight', 'down', 60.0,  0.015,  None),   # underweight / frail
]

# The organ-dysfunction signals above are correlated (lactate/HCO3/pH, BUN/creatinine,
# ...), so their sum overstates risk; shrink them all by a common factor.
HINGE_SCALE = 0.8

# Linear terms (logit per unit), on top of the hinges.
LINEAR = {
    'Age': 0.028,              # ~OR 1.32 per decade
    'GCS_last': -0.13,         # neurological status at 48 h: strongest single sign
    'GCS_min': -0.03,
    'GCS_max': -0.02,
    'ICUType_CSRU': -1.0,     # elective cardiac surgery: low mortality
    'ICUType_CCU': 0.0,
    'ICUType_SICU': 0.0,
    'ICUType_MICU': 0.25,
    'MechVent_missing': -0.30,  # never ventilated in 48 h
    # sicker patients get more tests: measured (vs. never) adds a little risk
    'Lactate_missing': -0.15,
    'Albumin_missing': -0.10,
    'Bilirubin_missing': -0.10,
    'pH_missing': -0.05,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    k = classes.index('in_hospital_death') if 'in_hospital_death' in classes else 1

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    units_w, units_b, units_out = [], [], []

    def var_of(f):
        return f.rsplit('_', 1)[0] if f.rsplit('_', 1)[-1] in ('min', 'max', 'last') else None

    def hinge_val(x, direction, t, cap):
        d = (x - t) if direction == 'up' else (t - x)
        d = max(d, 0.0)
        if cap is not None:
            d = min(d, abs(cap - t))
        return d

    for f, direction, t, s, cap in HINGES:
        s = s * HINGE_SCALE
        i = idx[f]
        sign = 1.0 if direction == 'up' else -1.0
        # relu(sign*(x - t))
        w = np.zeros(n); w[i] = sign
        units_w.append(w); units_b.append(-sign * t); units_out.append(s)
        if cap is not None:
            # minus relu(sign*(x - cap))  -> saturates at |cap - t|
            w2 = np.zeros(n); w2[i] = sign
            units_w.append(w2); units_b.append(-sign * cap); units_out.append(-s)
        # neutralise the hinge when the series was never recorded (fill value)
        v = var_of(f)
        if v is not None and v in FILL and (v + '_missing') in idx:
            W0[k, idx[v + '_missing']] -= s * hinge_val(FILL[v], direction, t, cap)

    # Interaction: ventilated medical-ICU patient (respiratory failure / sepsis)
    w = np.zeros(n); w[idx['ICUType_MICU']] = 1.0; w[idx['MechVent_missing']] = -1.0
    units_w.append(w); units_b.append(0.0); units_out.append(0.25)

    for f, c in LINEAR.items():
        W0[k, idx[f]] += c

    # Intercept: centre so that a typical patient (age 65, GCS 15, non-CSRU,
    # ventilated, normal labs) sits near logit -2.2 (~10% risk).
    b[k] = -2.2 - 0.028 * 65 + (0.13 + 0.03 + 0.02) * 15

    H = len(units_w)
    assert H <= 64, H
    W1 = np.array(units_w)
    b1 = np.array(units_b)
    W2 = np.zeros((2, H))
    W2[k] = np.array(units_out)
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
