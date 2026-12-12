"""Hand-specified, bounded biological priors for neoadjuvant breast pCR.

No fitting, patient data, file access, randomness, or external dependencies
beyond numpy. All coefficients below are judgments, not estimated effects.
"""

import numpy as np


# Rounded training medians published in TASK.md, used only as neutral origins.
# These are intensity z-scores, not log intensities or clinical cutoffs.
_MEDIAN = {
    'Estrogen.Rec.alpha.total': -0.16,
    'Estrogen.Rec.alpha.S118': -0.11,
    'Androgen.Rec.total': -0.33,
    'Cyclin.D1.total': -0.26,
    'Ki67.total': -0.36,
    'Cyclin.B1.total': -0.30,
    'Cyclin.A2.total': -0.19,
    'Histone.H3.S10': -0.13,
    'Aurora.A.T288.B.T232.C.T198': -0.23,
    'PLK1.T210': -0.06,
    'RB.S780': -0.17,
    'Caspase.3..cleaved.D175': -0.26,
    'Caspase.7..cleaved.D198': -0.20,
    'Caspase.9..cleaved.D330': -0.19,
    'PARP..cleaved.D214': -0.22,
    'ERBB2.total': -0.43,
    'ERBB2.Y1248': -0.30,
    'ERBB2.Y877': -0.11,
    'EGFR.Y1068': -0.31,
    'EGFR.Y1173': -0.31,
    'EGFR.Y1148': -0.08,
    'ERBB3.Y1289': -0.30,
    'PTEN.total': 0.04,
    'AKT.S473': -0.39,
    'AKT.T308': -0.35,
    'FOXO1.T24.FOXO3a.T32': -0.23,
    'GSK3aB.S21.S9': -0.16,
    'mTOR.S2448': -0.15,
    'S6RP.S240.S244': -0.30,
    'ERK1.2.T202.Y204': -0.30,
    'MEK1.2.S217.S221': -0.27,
    'p90RSK.S380': -0.27,
    'B.RAF.S445': -0.25,
    'MET.Y1234.Y1235': -0.12,
    'FAK.Y576.Y577': -0.18,
    'STAT3.Y705': -0.12,
    'RTK.ROR1.total': -0.11,
    'STAT1.Y701': -0.17,
    'HLA.DR.total': -0.22,
    'HLA.DR.DP.DQ.DX.total': -0.37,
    'PDL1..22C3.': -0.25,
    'PDL1..28.8.': -0.19,
    'PDL1..Atezolizumab.': -0.20,
    'PDL1..E1L3N.': -0.26,
    'PDL1..SP142.': -0.25,
    'CD3.epsilon': -0.27,
    'CD3.zeta': -0.27,
    'ZAP70.Y319.SYK.Y352': -0.12,
    'PD1..Pembrolizumab.': -0.26,
    'PD1..Nivolumab.': -0.04,
    'ATM.S1981': -0.16,
    'ATR.S428': -0.09,
    'CHK1.S345': -0.22,
    'CHK2.S33.S35': -0.24,
}


def build(features, classes):
    """Return the specified 149-input, two-logit model with 64 ReLUs."""
    if len(features) != 149 or len(set(features)) != 149:
        raise ValueError('Expected 149 distinct feature names')
    if len(classes) != 2 or set(classes) != {'no_pCR', 'pCR'}:
        raise ValueError('Expected the no_pCR and pCR classes')

    idx = {name: i for i, name in enumerate(features)}
    slope = np.zeros(len(features), dtype=np.float64)
    intercept = -1.10
    rows, offsets, output = [], [], []

    # Clinical priors at the published protein medians. Their modest sizes
    # leave room for correlated ER/HER2/proliferation protein information.
    clinical = {
        'HR': -0.80,
        'HER2': 0.35,
        'arm_Control': 0.00,
        'arm_VC': 0.85,
        'arm_AMG-386': 0.10,
        'arm_MK-2206': 0.45,
        'arm_N': 0.05,
        'arm_Pembro': 1.20,
        'arm_Pertuzumab': 0.80,
        'arm_TDM1/P': 0.85,
    }
    for name, value in clinical.items():
        slope[idx[name]] += value

    # For binary a,b, relu(a+b-1) is exactly their conjunction.
    # These encode regimen/subtype priors, not causal treatment effects.
    interactions = (
        ('HR', 'HER2', 0.10),
        ('arm_VC', 'HR', -0.65),
        ('arm_MK-2206', 'HR', -0.30),
        ('arm_MK-2206', 'HER2', 0.10),
        ('arm_N', 'HER2', 0.45),
        ('arm_Pembro', 'HR', 0.20),
        ('arm_Pertuzumab', 'HR', 0.15),
        ('arm_TDM1/P', 'HR', 0.10),
    )
    for first, second, weight in interactions:
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[first]] = 1.0
        row[idx[second]] = 1.0
        rows.append(row)
        offsets.append(-1.0)
        output.append(weight)

    def bounded(members, weight, lower, upper, gate=None):
        """Add weight * gate * clip(z, lower, upper), exactly for gate 0/1.

        z is a median-centered endpoint or weighted pathway mean.
        clip(z, L*g, U*g) = z + relu(L*g-z) - relu(z-U*g).
        This gives an exact binary gate with two units, even for extreme z;
        it needs neither multiplication at inference nor a large gate bias.
        With no gate, use g=1. Every interval contains zero.
        """
        nonlocal intercept
        if isinstance(members, str):
            members = {members: 1.0}
        if not lower < 0.0 < upper:
            raise ValueError('Clipping interval must straddle zero')
        if abs(sum(members.values()) - 1.0) > 1e-12:
            raise ValueError('Pathway coefficients must sum to one')
        vector = np.zeros(len(features), dtype=np.float64)
        center = 0.0
        for name, fraction in members.items():
            vector[idx[name]] = fraction
            center += fraction * _MEDIAN[name]

        # Linear part: weight*z, where z = vector@x - center.
        slope[:] += weight * vector
        intercept -= weight * center
        low_row = -vector.copy()
        high_row = vector.copy()
        if gate is None:
            low_bias = lower + center
            high_bias = -center - upper
        else:
            low_row[idx[gate]] += lower
            high_row[idx[gate]] -= upper
            low_bias = center
            high_bias = -center
        rows.extend((low_row, high_row))
        offsets.extend((low_bias, high_bias))
        output.extend((weight, -weight))

    # Luminal differentiation generally lowers cytotoxic pCR sensitivity.
    bounded('Estrogen.Rec.alpha.total', -0.50, -1.10, 1.60)
    bounded('Androgen.Rec.total', -0.12, -0.60, 1.60)
    bounded('Estrogen.Rec.alpha.S118', -0.08, -1.00, 1.60)
    bounded('Cyclin.D1.total', -0.05, -0.80, 1.60)

    # Several complementary proliferation measurements, with a shared modest
    # weight budget; a phosphosite is not treated as equivalent to Ki-67.
    bounded('Ki67.total', 0.32, -0.60, 2.00)
    bounded('Cyclin.B1.total', 0.18, -0.80, 1.80)
    bounded('Cyclin.A2.total', 0.13, -1.00, 1.80)
    bounded({
        'Histone.H3.S10': 0.45,
        'Aurora.A.T288.B.T232.C.T198': 0.25,
        'PLK1.T210': 0.15,
        'RB.S780': 0.15,
    }, 0.12, -1.00, 1.60)
    bounded({
        'Caspase.3..cleaved.D175': 0.25,
        'Caspase.7..cleaved.D198': 0.25,
        'Caspase.9..cleaved.D330': 0.10,
        'PARP..cleaved.D214': 0.40,
    }, 0.10, -1.00, 1.60)

    # All HER2-positive patients receive HER2-directed treatment. Neratinib
    # also targets EGFR/HER2 in HER2-negative patients. Abundance and activity
    # receive separate, bounded weights; neither replaces clinical HER2.
    bounded('ERBB2.total', 0.42, -0.60, 2.00, 'HER2')
    bounded({'ERBB2.Y1248': 0.65, 'ERBB2.Y877': 0.35},
            0.20, -0.75, 2.00, 'HER2')
    bounded('ERBB2.total', 0.08, -0.60, 2.00, 'arm_N')
    bounded({
        'ERBB2.Y1248': 0.40,
        'EGFR.Y1068': 0.20,
        'EGFR.Y1173': 0.20,
        'EGFR.Y1148': 0.10,
        'ERBB3.Y1289': 0.10,
    }, 0.20, -0.60, 1.60, 'arm_N')
    bounded('PTEN.total', 0.10, -1.20, 1.50, 'HER2')

    # Weak survival/resistance prior; a small reversal under the AKT inhibitor.
    # Phosphorylation/abundance is not a mutation or gene-loss measurement.
    akt = {
        'AKT.S473': 0.30,
        'AKT.T308': 0.30,
        'FOXO1.T24.FOXO3a.T32': 0.10,
        'GSK3aB.S21.S9': 0.10,
        'mTOR.S2448': 0.10,
        'S6RP.S240.S244': 0.10,
    }
    bounded(akt, -0.10, -0.80, 1.50)
    bounded(akt, 0.28, -0.80, 1.50, 'arm_MK-2206')
    bounded({
        'ERK1.2.T202.Y204': 0.45,
        'MEK1.2.S217.S221': 0.30,
        'p90RSK.S380': 0.15,
        'B.RAF.S445': 0.10,
    }, -0.10, -1.00, 1.60, 'HER2')
    bounded({
        'MET.Y1234.Y1235': 0.40,
        'FAK.Y576.Y577': 0.25,
        'STAT3.Y705': 0.20,
        'RTK.ROR1.total': 0.15,
    }, -0.12, -1.00, 1.60)

    # IFN-associated and antigen-presentation signals; most immune endpoints
    # exist only on array 3. Centering makes their absence nearly neutral.
    # Correlated antibodies share weights rather than receiving full effects.
    hla = {'HLA.DR.total': 0.60, 'HLA.DR.DP.DQ.DX.total': 0.40}
    pdl1 = {
        'PDL1..22C3.': 0.25,
        'PDL1..28.8.': 0.20,
        'PDL1..Atezolizumab.': 0.10,
        'PDL1..E1L3N.': 0.30,
        'PDL1..SP142.': 0.15,
    }
    bounded('STAT1.Y701', 0.12, -1.00, 1.80)
    bounded(hla, 0.16, -0.40, 1.80)
    bounded(pdl1, 0.07, -1.00, 1.80)
    bounded({
        'CD3.epsilon': 0.35,
        'CD3.zeta': 0.30,
        'ZAP70.Y319.SYK.Y352': 0.20,
        'PD1..Pembrolizumab.': 0.10,
        'PD1..Nivolumab.': 0.05,
    }, 0.05, -1.00, 1.50)
    bounded(hla, 0.28, -0.40, 1.80, 'arm_Pembro')
    bounded('STAT1.Y701', 0.12, -1.00, 1.80, 'arm_Pembro')
    bounded(pdl1, 0.10, -1.00, 1.80, 'arm_Pembro')

    # A deliberately weak replication-stress prior, not an HR-deficiency test.
    bounded({
        'ATM.S1981': 0.25,
        'ATR.S428': 0.15,
        'CHK1.S345': 0.35,
        'CHK2.S33.S35': 0.25,
    }, 0.06, -1.00, 1.50)

    # Additional dependence on surface target abundance for the ADC arm,
    # and on proliferation within otherwise less chemosensitive HR+ disease.
    bounded('ERBB2.total', 0.13, -0.60, 2.00, 'arm_TDM1/P')
    bounded({'Ki67.total': 0.50, 'Cyclin.B1.total': 0.30,
             'Cyclin.A2.total': 0.20}, 0.12, -0.75, 1.80, 'HR')

    if len(rows) != 64:
        raise AssertionError('The hand-written model should have 64 units')
    # Symmetric logits preserve the intended score exactly and respect class
    # names even if the caller supplies the two classes in the reverse order.
    sign = np.array([1.0 if name == 'pCR' else -1.0 for name in classes])
    return {
        'W0': 0.5 * sign[:, None] * slope[None, :],
        'b': 0.5 * sign * intercept,
        'W1': np.stack(rows),
        'b1': np.asarray(offsets, dtype=np.float64),
        'W2': 0.5 * sign[:, None] * np.asarray(output)[None, :],
    }
