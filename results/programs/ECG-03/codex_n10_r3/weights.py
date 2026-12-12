import numpy as np


def build(features, classes):
    """Hand-specified, bounded ECG morphology evidence; no fitted parameters."""
    idx = {f: i for i, f in enumerate(features)}
    positive = classes.index('mi_statement')
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[positive] = -1.35 - .004 * 160.
    # Mild QRS prolongation can accompany scar; pronounced prolongation
    # is downweighted below because conduction disease mimics Q/QS patterns.
    w0[positive, idx['QRS_Dur_Global']] = .004
    rows, offsets, outputs = [], [], []

    def ramp(coefficients, threshold, width, strength):
        # strength * clip((a @ x - threshold) / width, 0, 1).
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient / width
        rows.extend((row, row.copy()))
        offsets.extend((-threshold / width, -threshold / width - 1.0))
        outputs.extend((strength, -strength))

    # ECGdeli's R is the signed dominant deflection. For a positive R,
    # -Q - rho*R measures an abnormally deep initial Q; for a negative R,
    # it measures loss of the initial positive r relative to the deep S/QS.
    q_rules = (
        ('I',   .20, .030, .22, .65),
        ('II',  .20, .030, .25, 1.10),
        ('III', .20, .050, .25, .60),
        ('aVL', .20, .050, .22, .45),
        ('aVF', .20, .030, .25, 1.20),
        ('V1',  .10, .015, .12, .10),
        ('V2',  .12, .015, .16, .35),
        ('V3',  .15, .025, .20, .35),
        ('V4',  .20, .025, .22, .55),
        ('V5',  .20, .030, .22, .60),
        ('V6',  .20, .030, .22, .55),
    )
    for lead, ratio, threshold, width, strength in q_rules:
        ramp({'Q_Amp_' + lead: -1., 'R_Amp_' + lead: -ratio},
             threshold, width, strength)

    # Loss of the initial positive r in a negative-dominant chest complex.
    # Subtract the same bounded evidence when R is reliably positive: a
    # normal early transition has a small negative Q, not a missing r.
    for lead, initial_r, width, strength in (
        ('V1', .08, .10, .45),
        ('V2', .20, .20, 1.40),
        ('V3', .30, .30, 1.30),
    ):
        ramp({'Q_Amp_' + lead: -1.}, -initial_r, width, strength)
        ramp({'R_Amp_' + lead: 1.}, .05, .30, -strength)

    # Persistently negative dominant QRS in the later chest leads.
    ramp({'R_Amp_V4': -1.}, -.30, .80, .45)
    ramp({'R_Amp_V5': -1.}, -.10, .80, .30)
    ramp({'R_Amp_V4': -1., 'R_Amp_V5': -1.}, -1.00, 1.20, .30)

    # An inferior negative main deflection followed by a positive turning
    # point is more suggestive of Qr than the usual rS axis pattern.
    for lead, strength in (('II', .35), ('III', .25), ('aVF', .40)):
        ramp({'S_Amp_' + lead: 1., 'Q_Amp_' + lead: -1.},
             .10, .30, strength)

    # Flat or inverted regional T waves provide modest supporting evidence.
    for leads, threshold, width, strength in (
        (('II', 'aVF'), -.25, .60, .60),
        (('I', 'V6'), -.20, .55, .60),
        (('V2', 'V3'), -.50, 1.00, .65),
        (('V4', 'V5'), -.40, .80, .65),
    ):
        ramp({'T_Amp_' + lead: -1. for lead in leads},
             threshold, width, strength)

    # Very wide QRS and high lateral voltage offer alternative explanations
    # for abnormal depolarization and secondary repolarization changes.
    ramp({'QRS_Dur_Global': 1.}, 200., 35., -1.00)
    ramp({'R_Amp_V5': 1., 'R_Amp_V6': 1.}, 4., 2., -.30)

    w1 = np.stack(rows)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = outputs
    return {'W0': w0, 'b': b, 'W1': w1,
            'b1': np.asarray(offsets), 'W2': w2}
