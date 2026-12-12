import numpy as np


def build(features, classes):
    """Build a bounded clinical risk score using only hand-specified constants.

    Each ordinary term is a clipped ramp implemented by two ReLUs:
        clip(z, 0, 1) = relu(z) - relu(z - 1).
    The score is an uncalibrated ranking score, not a sepsis probability.
    """
    features = tuple(features)
    classes = tuple(classes)
    if len(features) != 80 or len(set(features)) != 80:
        raise ValueError('Expected 80 distinct feature names')
    if len(classes) != 2 or set(classes) != {'no_sepsis', 'sepsis'}:
        raise ValueError('Expected no_sepsis and sepsis classes')

    index = {name: i for i, name in enumerate(features)}
    positive = classes.index('sepsis')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # A reference offset only: it does not affect AUROC or imply calibration.
    b[positive] = -3.8
    rows, offsets, output_weights = [], [], []

    def hinge(coefficients, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[index[name]] = coefficient
        rows.append(row)
        offsets.append(offset)
        output_weights.append(weight)

    def clipped_affine(coefficients, offset, weight):
        hinge(coefficients, offset, weight)
        hinge(coefficients, offset - 1.0, -weight)

    def ramp(name, start, end, weight):
        # Reversing the endpoints gives a low-value risk term.
        scale = 1.0 / (end - start)
        clipped_affine({name: scale}, -start * scale, weight)

    # (feature, no-excess-risk endpoint, full-contribution endpoint, maximum).
    # Correlated blood pressure, oxygenation, renal and acid-base signals have
    # modest individual weights to limit repeated counting of one process.
    clinical_ramps = (
        ('HR',                90.0, 130.0, 0.80),
        ('Temp',              37.3,  39.3, 1.50),
        ('Temp',              36.0,  34.5, 0.70),
        ('Resp',              18.0,  30.0, 1.05),
        ('MAP',               75.0,  50.0, 0.65),
        ('SBP',              100.0,  70.0, 0.25),
        ('O2Sat',             95.0,  85.0, 0.40),
        ('FiO2',               0.35,  0.80, 0.40),
        ('Lactate',            1.8,   4.0, 1.00),
        ('Lactate',            4.0,   8.0, 0.30),
        ('WBC',               12.0,  24.0, 0.55),
        ('WBC',                4.0,   1.0, 0.65),
        ('Platelets',        150.0,  50.0, 0.60),
        ('Creatinine',         1.2,   3.5, 0.45),
        ('Bilirubin_total',    1.2,   5.0, 0.45),
        ('BUN',               22.0,  70.0, 0.25),
        ('BaseExcess',        -3.0, -12.0, 0.20),
        ('HCO3',              22.0,  12.0, 0.15),
        ('pH',                 7.35,  7.15, 0.25),
        ('Glucose',          180.0, 300.0, 0.15),
        ('Glucose',           70.0,  40.0, 0.15),
        ('PTT',               40.0,  90.0, 0.15),
        ('Fibrinogen',       200.0, 100.0, 0.15),
        ('Age',               45.0,  85.0, 0.20),
        # HospAdmTime is negative for time spent in hospital before ICU entry.
        ('HospAdmTime',      -24.0, -168.0, 0.25),
    )
    for specification in clinical_ramps:
        ramp(*specification)

    # A diminishing duration prior: 0 at <=6 hours, .45 at 24 hours,
    # .90 at 72 hours, and 1.10 at >=168 hours. Four slope changes suffice.
    # It accounts weakly for accumulated risk and persistent positive labels.
    for hour, slope_change_per_day in (
        (6.0, 0.600), (24.0, -0.375),
        (72.0, -0.175), (168.0, -0.050),
    ):
        hinge({'ICULOS': 1.0 / 24.0}, -hour / 24.0, slope_change_per_day)

    # Bounded joint stress terms. These reward combined abnormalities but are
    # not logical AND gates: one sufficiently extreme value can activate one.
    clipped_affine(
        {'Temp': 1.0 / 2.0, 'HR': 1.0 / 80.0},
        -37.5 / 2.0 - 100.0 / 80.0, 0.45,
    )
    clipped_affine(
        {'Temp': 1.0 / 2.0, 'Resp': 1.0 / 24.0},
        -37.5 / 2.0 - 22.0 / 24.0, 0.40,
    )
    clipped_affine(
        {'MAP': -1.0 / 35.0, 'Resp': 1.0 / 20.0},
        70.0 / 35.0 - 22.0 / 20.0, 0.35,
    )

    # A current observation contributes a small workup/monitoring signal.
    # Missingness does not erase a carried-forward abnormal measurement.
    # Shared routine panels are not counted repeatedly across every analyte.
    for name, weight in (
        ('Lactate', 0.20), ('Temp', 0.04), ('WBC', 0.05),
        ('pH', 0.04), ('Bilirubin_total', 0.04),
    ):
        b[positive] += weight
        W0[positive, index[name + '_missing']] = -weight

    W1 = np.stack(rows)
    b1 = np.asarray(offsets, dtype=np.float64)
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = output_weights
    assert len(rows) == 60
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
