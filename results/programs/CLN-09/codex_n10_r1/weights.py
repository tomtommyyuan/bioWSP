"""Deterministic, manually specified I-SPY2 response model; no fitting."""

import numpy as np

MODEL_LABEL = '09_tighter_caps'


# Approximate regimen/subtype response priors from breast-cancer biology and
# the qualitative results of the I-SPY2 regimens. These are judgment calls,
# not response frequencies extracted from the supplied data.
# Columns: HR-HER2-, HR+HER2-, HR-HER2+, HR+HER2+.
ARM_PRIORS = {
    'arm_Control': (0.26, 0.14, 0.52, 0.32),
    'arm_VC': (0.51, 0.16, 0.52, 0.32),
    'arm_AMG-386': (0.32, 0.16, 0.56, 0.34),
    'arm_MK-2206': (0.43, 0.17, 0.65, 0.40),
    'arm_N': (0.25, 0.13, 0.57, 0.34),
    'arm_Pembro': (0.60, 0.32, 0.52, 0.32),
    'arm_Pertuzumab': (0.26, 0.14, 0.67, 0.43),
    'arm_TDM1/P': (0.26, 0.14, 0.65, 0.46),
}


# Each signature is a weighted average of median-centred endpoint values.
# Repeated measurements of a pathway share a weight rather than each getting
# a full independent effect. Tuple: coefficient, optional binary gate,
# ((feature, published training median, averaging weight), ...).
SIGNATURES = (
    (-0.55, None, (('Estrogen.Rec.alpha.total', -0.16, 1.0),)),
    (-0.15, None, (('Androgen.Rec.total', -0.33, 1.0),)),
    (0.50, 'HER2', (('ERBB2.total', -0.43, 1.0),)),
    (0.30 * 0.65, 'HER2', (('ERBB2.Y1248', -0.30, 1.0),)),
    (0.30 * 0.35, 'HER2', (('ERBB2.Y877', -0.11, 1.0),)),
    (0.35, None, (('Ki67.total', -0.36, 1.0),)),
    (0.35 * 0.30, None, (('Cyclin.A2.total', -0.19, 1.0),)),
    (0.35 * 0.35, None, (('Cyclin.B1.total', -0.30, 1.0),)),
    (0.35 * 0.20, None, (('Histone.H3.S10', -0.13, 1.0),)),
    (0.35 * 0.15, None,
     (('Aurora.A.T288.B.T232.C.T198', -0.23, 1.0),)),
    (0.25, None, (('HLA.DR.DP.DQ.DX.total', -0.37, 0.50),
                 ('HLA.DR.total', -0.22, 0.50))),
    (0.10, None, (('CD3.epsilon', -0.27, 0.40),
                 ('CD3.zeta', -0.27, 0.40),
                 ('ZAP70.Y319.SYK.Y352', -0.12, 0.20))),
    (0.10, None, (('PDL1..22C3.', -0.25, 0.25),
                 ('PDL1..28.8.', -0.19, 0.25),
                 ('PDL1..Atezolizumab.', -0.20, 0.25),
                 ('PDL1..E1L3N.', -0.26, 0.25))),
    (0.12, None, (('STAT1.Y701', -0.17, 1.0),)),
    (0.10, None, (('Caspase.3..cleaved.D175', -0.26, 0.25),
                 ('Caspase.7..cleaved.D198', -0.20, 0.25),
                 ('Caspase.9..cleaved.D330', -0.19, 0.20),
                 ('PARP..cleaved.D214', -0.22, 0.30))),
    (0.10, None, (('CHK1.S345', -0.22, 0.35),
                 ('CHK2.S33.S35', -0.24, 0.20),
                 ('ATR.S428', -0.09, 0.20),
                 ('H2A.X.S139', -0.28, 0.25))),
    (-0.12, None, (('AKT.S473', -0.39, 0.35),
                  ('AKT.T308', -0.35, 0.35),
                  ('mTOR.S2448', -0.15, 0.15),
                  ('S6RP.S240.S244', -0.30, 0.15))),
    (-0.12, None, (('MET.Y1234.Y1235', -0.12, 0.35),
                  ('STAT3.Y705', -0.12, 0.35),
                  ('RTK.ROR1.total', -0.11, 0.30))),
    (-0.12, None, (('Cyclin.D1.total', -0.26, 0.50),
                  ('STAT5.Y694', -0.28, 0.25),
                  ('Estrogen.Rec.alpha.S118', -0.11, 0.25))),
    (-0.08, 'HER2', (('ERBB3.Y1289', -0.30, 0.50),
                     ('Heregulin.total', -0.21, 0.50))),
    (0.40, 'arm_MK-2206', (('AKT.S473', -0.39, 0.50),
                          ('AKT.T308', -0.35, 0.50))),
    (0.45, 'arm_Pembro', (('HLA.DR.DP.DQ.DX.total', -0.37, 0.50),
                         ('HLA.DR.total', -0.22, 0.50))),
    (0.15, 'arm_Pembro', (('PDL1..22C3.', -0.25, 0.25),
                         ('PDL1..28.8.', -0.19, 0.25),
                         ('PDL1..Atezolizumab.', -0.20, 0.25),
                         ('PDL1..E1L3N.', -0.26, 0.25))),
    (0.20, 'arm_N', (('EGFR.Y1068', -0.31, 0.25),
                    ('EGFR.Y1173', -0.31, 0.25),
                    ('ERBB2.Y1248', -0.30, 0.50))),
)


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if set(classes) != {'no_pCR', 'pCR'} or len(classes) != 2:
        raise ValueError('Expected the two response classes')
    n = len(features)
    w0 = np.zeros(n, dtype=np.float64)
    bias = 0.0
    rows, offsets, out = [], [], []

    def unit(terms, intercept, coefficient):
        if coefficient == 0.0:
            return
        row = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] += value
        rows.append(row)
        offsets.append(intercept)
        out.append(coefficient)

    # Factor the clinical table around the control arm and omit interactions
    # for receptor/arm combinations excluded by trial eligibility. On valid
    # trial inputs this is exactly the original clinical prior table.
    a0, h0, e0, he0 = [np.log(p / (1.0 - p))
                       for p in ARM_PRIORS['arm_Control']]
    bias = a0
    w0[idx['HR']] = h0 - a0
    w0[idx['HER2']] = e0 - a0
    interaction0 = he0 - h0 - e0 + a0
    unit({'HR': 1.0, 'HER2': 1.0}, -1.0, interaction0)
    for arm, probabilities in ARM_PRIORS.items():
        if arm == 'arm_Control':
            continue
        a, h, e, he = [np.log(p / (1.0 - p)) for p in probabilities]
        if arm in ('arm_Pertuzumab', 'arm_TDM1/P'):
            w0[idx[arm]] = e - e0
            unit({arm: 1.0, 'HR': 1.0}, -1.0, he - e - he0 + e0)
        else:
            w0[idx[arm]] = a - a0
            unit({arm: 1.0, 'HR': 1.0}, -1.0, h - a - h0 + a0)
            if arm not in ('arm_VC', 'arm_Pembro'):
                unit({arm: 1.0, 'HER2': 1.0}, -1.0, e - a - e0 + a0)
                unit({arm: 1.0, 'HR': 1.0, 'HER2': 1.0}, -2.0,
                     he - h - e + a - interaction0)

    # clip(z, -1, 1) = -1 + relu(z + 1) - relu(z - 1).
    # Binary gates move both hinges by 64 when off: all documented protein
    # values then fall below both hinges. This realizes regimen-specific
    # effects in a single hidden layer. No missingness indicator is used.
    for coefficient, gate, endpoints in SIGNATURES:
        terms = {name: weight for name, median, weight in endpoints}
        centre = -sum(median * weight for name, median, weight in endpoints)
        if gate is None:
            bias -= coefficient
        else:
            terms[gate] = 64.0
            centre -= 64.0
            w0[idx[gate]] -= coefficient
        unit(terms, centre + 1.0, coefficient)
        unit(terms, centre - 1.0, -coefficient)

    # Receptor calls and protein abundance represent overlapping biology.
    # Partially shrink the categorical separation when proteins are included.
    w0[idx['HER2']] -= 0.40
    w0[idx['HR']] += 0.25

    assert len(rows) <= 64

    positive = classes.index('pCR')
    W0 = np.zeros((2, n), dtype=np.float64)
    W0[positive] = w0
    b = np.zeros(2, dtype=np.float64)
    b[positive] = bias
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = out
    return {'W0': W0, 'b': b, 'W1': np.asarray(rows),
            'b1': np.asarray(offsets), 'W2': W2}
