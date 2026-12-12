import numpy as np


# All constants are expert choices. No patient data or fitted coefficients.
PROTEIN_SCALE = 0.5


def build(features, classes):
    """Hand-written response score, compiled into one ReLU hidden layer."""
    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=float)
    intercept = -0.65
    rows, biases, outputs = [], [], []

    def linear_term(name, coefficient):
        linear[idx[name]] += coefficient

    def relu_term(coefficients, bias, output):
        row = np.zeros(len(features), dtype=float)
        for name, value in coefficients.items():
            row[idx[name]] += value
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    def conjunction(names, coefficient):
        # Exactly the AND indicator when the inputs are binary.
        relu_term({name: 1.0 for name in names}, 1.0 - len(names), coefficient)

    # Approximate trial-era subtype and assigned-regimen response patterns.
    linear_term('HR', -1.10)
    linear_term('HER2', 0.80)
    conjunction(('HR', 'HER2'), 0.10)
    for arm, coefficient in {
        'arm_Control': 0.00,
        'arm_VC': 0.65,
        'arm_AMG-386': 0.20,
        'arm_MK-2206': 0.50,
        'arm_N': -0.10,
        'arm_Pembro': 0.95,
        'arm_Pertuzumab': 0.80,
        'arm_TDM1/P': 0.60,
    }.items():
        linear_term(arm, coefficient)
    conjunction(('arm_VC', 'HR'), -0.50)
    conjunction(('arm_MK-2206', 'HER2'), 0.25)
    conjunction(('arm_MK-2206', 'HR'), -0.10)
    conjunction(('arm_N', 'HER2'), 0.55)
    conjunction(('arm_Pembro', 'HR'), 0.05)

    def signal(members, coefficient, gate=None, lower=-1.0, upper=1.0):
        """Bound a median-centered protein or prespecified protein average.

        Each member is (feature name, within-program weight, published median).
        A gate uses a margin of 64, beyond the stated protein intensity range.
        Missing endpoints therefore contribute approximately zero, and large
        intensities cannot dominate the score.
        """
        nonlocal intercept
        coefficient *= PROTEIN_SCALE
        if coefficient == 0.0:
            return
        coefficients = {name: weight for name, weight, median in members}
        center = sum(weight * median for name, weight, median in members)
        shift = -center
        if gate is None:
            intercept += coefficient * lower
        else:
            coefficients[gate] = coefficients.get(gate, 0.0) + 64.0
            shift -= 64.0
            linear_term(gate, coefficient * lower)
        relu_term(coefficients, shift - lower, coefficient)
        relu_term(coefficients, shift - upper, -coefficient)

    def individual_signal(members, coefficient, gate=None):
        # Bound each assay separately before combining evidence, so one
        # exceptionally bright antibody cannot saturate an entire program.
        for name, weight, median in members:
            signal([(name, 1.0, median)], coefficient * weight, gate=gate)

    # Luminal differentiation generally lowers cytotoxic pCR probability.
    individual_signal([('Estrogen.Rec.alpha.total', 0.82, -0.16),
            ('Estrogen.Rec.alpha.S118', 0.18, -0.11)], -0.55)
    signal([('Androgen.Rec.total', 1.0, -0.33)], -0.12)
    signal([('Cyclin.D1.total', 1.0, -0.26)], -0.08)
    signal([('STAT5.Y694', 1.0, -0.28)], -0.10)

    # Cycling cells are more vulnerable to taxanes and anthracyclines.
    individual_signal([('Ki67.total', 0.40, -0.36),
            ('Cyclin.B1.total', 0.30, -0.30),
            ('Cyclin.A2.total', 0.20, -0.19),
            ('Histone.H3.S10', 0.10, -0.13)], 0.65)

    # HER2 abundance and activation support response to HER2-directed regimens.
    signal([('ERBB2.total', 1.0, -0.43)], 0.50, gate='HER2')
    signal([('ERBB2.Y1248', 1.0, -0.30)], 0.38, gate='HER2')
    signal([('ERBB2.Y1248', 0.50, -0.30),
            ('EGFR.Y1173', 0.25, -0.31),
            ('EGFR.Y1068', 0.25, -0.31)], 0.40, gate='arm_N')

    # Epithelial antigen presentation / interferon response are relevant even
    # after laser capture. T-cell markers get smaller weights than HLA/STAT1.
    hla = [('HLA.DR.DP.DQ.DX.total', 0.50, -0.37),
           ('HLA.DR.total', 0.50, -0.22)]
    stat1 = [('STAT1.Y701', 1.0, -0.17)]
    cd3 = [('CD3.epsilon', 0.60, -0.27), ('CD3.zeta', 0.40, -0.27)]
    pdl1 = [('PDL1..22C3.', 0.30, -0.25),
            ('PDL1..28.8.', 0.20, -0.19),
            ('PDL1..Atezolizumab.', 0.15, -0.20),
            ('PDL1..E1L3N.', 0.25, -0.26),
            ('PDL1..SP142.', 0.10, -0.25)]
    for members, common, pembro in ((hla, 0.35, 1.00),
                                    (stat1, 0.18, 0.30),
                                    (cd3, 0.10, 0.00),
                                    (pdl1, 0.12, 0.40)):
        if members is hla:
            individual_signal(members, common)
            individual_signal(members, pembro, gate='arm_Pembro')
            continue
        signal(members, common)
        signal(members, pembro, gate='arm_Pembro')

    # PI3K/AKT survival signaling can resist chemotherapy, but it also supplies
    # a drug target in the MK-2206 arm. Correlated sites share a weight budget.
    akt = [('AKT.S473', 0.50, -0.39), ('AKT.T308', 0.50, -0.35)]
    mtor = [('mTOR.S2448', 0.35, -0.15),
            ('S6RP.S240.S244', 0.35, -0.30),
            ('p70S6K.T389', 0.15, -0.24),
            ('X4EBP1.S65', 0.15, -0.21)]
    signal(akt, -0.10)
    signal(akt, 0.80, gate='arm_MK-2206')
    signal(mtor, 0.40, gate='arm_MK-2206')

    # Modest penalties for alternate survival / mesenchymal signaling.
    signal([('ERK1.2.T202.Y204', 0.60, -0.30),
            ('MEK1.2.S217.S221', 0.40, -0.27)], -0.10)
    signal([('MET.Y1234.Y1235', 0.40, -0.12),
            ('IGF1R.Y1131.IR.Y1146', 0.30, -0.15),
            ('FAK.Y576.Y577', 0.30, -0.18)], -0.12)
    signal([('RTK.ROR1.total', 1.0, -0.11)], -0.08)

    # Baseline apoptosis and replication stress are weak supporting signals.
    signal([('Caspase.7..cleaved.D198', 0.35, -0.20),
            ('Caspase.9..cleaved.D330', 0.25, -0.19),
            ('PARP..cleaved.D214', 0.40, -0.22)], 0.10)
    ddr = [('CHK1.S345', 0.40, -0.22), ('ATR.S428', 0.30, -0.09),
           ('H2A.X.S139', 0.30, -0.28)]
    signal(ddr, 0.10)

    assert len(rows) <= 64
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    w2 = np.zeros((len(classes), len(rows)), dtype=float)
    for label, sign in (('no_pCR', -0.5), ('pCR', 0.5)):
        c = classes.index(label)
        w0[c] = sign * linear
        b[c] = sign * intercept
        w2[c] = sign * np.asarray(outputs)
    return {'W0': w0, 'b': b, 'W1': np.asarray(rows),
            'b1': np.asarray(biases), 'W2': w2}
