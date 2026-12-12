import numpy as np


def build(features, classes):
    """Hand-written ECG rules; no data access, estimation, or randomness."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('mi_statement')
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[positive] = -1.45
    rows, offsets, contributions = [], [], []

    def hinge(terms, offset, weight):
        row = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(offset)
        contributions.append(weight)

    def ramp(terms, offset, width, weight):
        # weight * clip((terms @ x + offset) / width, 0, 1).
        scaled = {key: value / width for key, value in terms.items()}
        hinge(scaled, offset / width, weight)
        hinge(scaled, offset / width - 1.0, -weight)

    # A negative Q before a positive dominant complex, or a small initial
    # positive r before a negative dominant complex, both raise this score.
    # Ratios are represented by linear inequalities, without dividing by R.
    q_rules = [
        ('I', .25, .025, .15, .45),
        ('II', .25, .025, .15, 1.10),
        ('III', .25, .060, .20, .25),
        ('aVL', .25, .040, .15, .50),
        ('aVF', .25, .025, .15, .95),
        ('V1', .10, .015, .12, .45),
        ('V2', .12, .025, .18, 1.10),
        ('V3', .15, .025, .22, 1.00),
        ('V4', .20, .025, .25, .75),
        ('V5', .25, .025, .20, .65),
        ('V6', .25, .025, .16, .60),
    ]
    for lead, ratio, floor, width, weight in q_rules:
        ramp({'Q_Amp_' + lead: -1.0, 'R_Amp_' + lead: -ratio,
              'S_Amp_' + lead: .35},
             -floor, width, weight)

    # Early positive forces occur at Q when the main deflection is negative,
    # and at R when it is positive. Reward their absence in septal leads.
    # The two capped positive amplitudes avoid treating every negative main
    # deflection as an absent textbook R wave.
    for lead, threshold, weight in [('V1', .10, .50),
                                    ('V2', .20, .90), ('V3', .25, .70)]:
        bias[positive] += weight
        ramp({'Q_Amp_' + lead: 1.0}, 0.0, threshold, -weight)
        ramp({'R_Amp_' + lead: 1.0}, 0.0, threshold, -weight)

    # Late transition and loss of dominant positive forces support scar.
    for lead, threshold, width, weight in [
        ('V4', .65, 1.5, .45),
        ('V5', .70, 1.3, .45), ('V6', .55, 1.0, .30),
    ]:
        ramp({'R_Amp_' + lead: -1.0}, threshold, width, weight)

    # Modest contributions from coherent regional repolarization changes.
    territories = [
        (('II', 'aVF'), .01, .14, .80),
        (('I', 'aVL'), -.01, .15, .50),
        (('V2', 'V3'), .02, .25, .90),
        (('V4', 'V5', 'V6'), .01, .20, .90),
    ]
    for leads, threshold, width, weight in territories:
        ramp({'T_Amp_' + lead: -1.0 / len(leads) for lead in leads},
             threshold, width, weight)

    # Concordant QRS changes in an anatomical territory receive extra weight.
    ratios = {lead: ratio for lead, ratio, _, _, _ in q_rules}
    for leads, threshold, width, weight in [
        (('II', 'aVF'), .04, .18, .70),
        (('V1', 'V2', 'V3'), .025, .12, .65),
        (('V3', 'V4'), .05, .20, .40),
        (('I', 'aVL', 'V5', 'V6'), .05, .18, .45),
    ]:
        terms = {}
        for lead in leads:
            terms['Q_Amp_' + lead] = -1.0 / len(leads)
            terms['R_Amp_' + lead] = -ratios[lead] / len(leads)
            terms['S_Amp_' + lead] = .35 / len(leads)
        ramp(terms, -threshold, width, weight)

    # Reciprocal ST contrasts are less sensitive to a diffuse baseline shift.
    ramp({'ST_Elev_II': .5, 'ST_Elev_aVF': .5,
          'ST_Elev_I': -.5, 'ST_Elev_aVL': -.5}, -.18, .30, .25)
    ramp({'ST_Elev_V2': 1/3, 'ST_Elev_V3': 1/3, 'ST_Elev_V4': 1/3,
          'ST_Elev_II': -.5, 'ST_Elev_aVF': -.5}, -.35, .40, .25)

    # Very wide complexes suggest competing conduction-related explanations.
    # Thresholds follow the supplied toolbox scale, not manual ECG intervals.
    ramp({'QRS_Dur_Global': 1.0}, -185.0, 55.0, -.45)
    # Large left-ventricular voltage can explain secondary ST/T abnormalities.
    # Negative dominant V1 approximates S, while positive V5 approximates R.
    ramp({'R_Amp_V1': -1.0, 'R_Amp_V5': 1.0}, -3.5, 1.5, -.40)
    assert len(rows) <= 64
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = contributions
    return {'W0': w0, 'b': bias, 'W1': np.asarray(rows),
            'b1': np.asarray(offsets), 'W2': w2}
