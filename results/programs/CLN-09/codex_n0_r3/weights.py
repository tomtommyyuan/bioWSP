"""Hand-specified biological response score; no training or data-dependent fitting.

All coefficients and centering values are explicit prior choices. The centering
values are the rounded medians supplied in TASK.md. The hidden layer implements
bounded protein contributions and treatment/subtype interactions.
"""

import numpy as np


# Only the endpoints used by the model need a reference value. An endpoint
# imputed at its reported median consequently contributes approximately zero.
MEDIANS = {
    "AKT.S473": -0.39,
    "AKT.T308": -0.35,
    "Androgen.Rec.total": -0.33,
    "ATM.S1981": -0.16,
    "ATR.S428": -0.09,
    "Aurora.A.T288.B.T232.C.T198": -0.23,
    "Caspase.3..cleaved.D175": -0.26,
    "Caspase.7..cleaved.D198": -0.20,
    "Caspase.9..cleaved.D330": -0.19,
    "CD3.epsilon": -0.27,
    "CD3.zeta": -0.27,
    "CHK1.S345": -0.22,
    "CHK2.S33.S35": -0.24,
    "Cyclin.A2.total": -0.19,
    "Cyclin.B1.total": -0.30,
    "Cyclin.D1.total": -0.26,
    "EGFR.total": -0.21,
    "EGFR.Y1068": -0.31,
    "EGFR.Y1173": -0.31,
    "ERBB2.total": -0.43,
    "ERBB2.Y1248": -0.30,
    "ERBB2.Y877": -0.11,
    "ERBB3.Y1289": -0.30,
    "Estrogen.Rec.alpha.S118": -0.11,
    "Estrogen.Rec.alpha.total": -0.16,
    "FAK.Y576.Y577": -0.18,
    "FOXO1.T24.FOXO3a.T32": -0.23,
    "GSK3aB.S21.S9": -0.16,
    "Histone.H3.S10": -0.13,
    "HLA.DR.DP.DQ.DX.total": -0.37,
    "HLA.DR.total": -0.22,
    "Ki67.total": -0.36,
    "MET.Y1234.Y1235": -0.12,
    "mTOR.S2448": -0.15,
    "p53.S15": -0.32,
    "p70S6K.T389": -0.24,
    "PARP..cleaved.D214": -0.22,
    "PDL1..22C3.": -0.25,
    "PDL1..28.8.": -0.19,
    "PDL1..E1L3N.": -0.26,
    "PDL1..SP142.": -0.25,
    "PLK1.T210": -0.06,
    "RTK.ROR1.total": -0.11,
    "S6RP.S240.S244": -0.30,
    "STAT1.Y701": -0.17,
    "STAT3.Y705": -0.12,
    "X4EBP1.S65": -0.21,
    "ZAP70.Y319.SYK.Y352": -0.12,
}


# Convex averages prevent a collection of correlated antibodies from receiving
# the sum of several full pathway effects. These are not inferred activities.
MODULES = {
    "ki67": {"Ki67.total": 1.0},
    "cyclin_b": {"Cyclin.B1.total": 1.0},
    "cyclin_a": {"Cyclin.A2.total": 1.0},
    "mitosis": {
        "Histone.H3.S10": 0.50,
        "Aurora.A.T288.B.T232.C.T198": 0.30,
        "PLK1.T210": 0.20,
    },
    "er": {"Estrogen.Rec.alpha.total": 1.0},
    "phospho_er": {"Estrogen.Rec.alpha.S118": 1.0},
    "ar": {"Androgen.Rec.total": 1.0},
    "cyclin_d": {"Cyclin.D1.total": 1.0},
    "her2_abundance": {"ERBB2.total": 1.0},
    "her2_activation": {"ERBB2.Y1248": 0.65, "ERBB2.Y877": 0.35},
    "egfr": {"EGFR.total": 1.0},
    "stat1": {"STAT1.Y701": 1.0},
    "mhc_ii": {"HLA.DR.total": 0.50, "HLA.DR.DP.DQ.DX.total": 0.50},
    "immune": {
        "CD3.epsilon": 0.15,
        "CD3.zeta": 0.10,
        "ZAP70.Y319.SYK.Y352": 0.10,
        "PDL1..E1L3N.": 0.25,
        "PDL1..22C3.": 0.15,
        "PDL1..28.8.": 0.15,
        "PDL1..SP142.": 0.10,
    },
    "apoptosis": {
        "Caspase.3..cleaved.D175": 0.20,
        "Caspase.7..cleaved.D198": 0.25,
        "Caspase.9..cleaved.D330": 0.15,
        "PARP..cleaved.D214": 0.40,
    },
    "akt": {
        "AKT.S473": 0.45,
        "AKT.T308": 0.35,
        "FOXO1.T24.FOXO3a.T32": 0.10,
        "GSK3aB.S21.S9": 0.10,
    },
    "translation": {
        "S6RP.S240.S244": 0.35,
        "p70S6K.T389": 0.25,
        "X4EBP1.S65": 0.25,
        "mTOR.S2448": 0.15,
    },
    "bypass": {
        "MET.Y1234.Y1235": 0.35,
        "STAT3.Y705": 0.30,
        "FAK.Y576.Y577": 0.20,
        "RTK.ROR1.total": 0.15,
    },
    "pan_her": {
        "EGFR.Y1068": 0.25,
        "EGFR.Y1173": 0.20,
        "EGFR.total": 0.20,
        "ERBB2.Y1248": 0.25,
        "ERBB3.Y1289": 0.10,
    },
    "proliferation": {
        "Ki67.total": 0.40,
        "Cyclin.B1.total": 0.25,
        "Cyclin.A2.total": 0.20,
        "Histone.H3.S10": 0.15,
    },
    # All these assays are on array 1, where VC patients were measured. This is
    # a weak replication-stress prior, not an assay for BRCA mutation or HRD.
    "replication_stress": {
        "ATR.S428": 0.20,
        "CHK1.S345": 0.30,
        "CHK2.S33.S35": 0.15,
        "ATM.S1981": 0.20,
        "p53.S15": 0.15,
    },
}


# (module, score slope, lower bound, upper bound), in centered array SD units.
# Broad sensitivity and differentiation markers have the largest common slopes.
COMMON = (
    ("ki67", 0.28, -0.50, 2.00),
    ("cyclin_b", 0.17, -0.80, 2.00),
    ("cyclin_a", 0.12, -1.00, 2.00),
    ("mitosis", 0.14, -1.00, 2.00),
    ("er", -0.36, -1.50, 2.00),
    ("phospho_er", -0.08, -1.00, 2.00),
    ("ar", -0.12, -0.60, 2.00),
    ("cyclin_d", -0.06, -0.75, 2.00),
    ("her2_abundance", 0.06, -0.60, 2.50),
    ("her2_activation", 0.04, -0.60, 2.00),
    ("egfr", 0.05, -1.00, 2.00),
    ("stat1", 0.15, -1.00, 2.00),
    ("mhc_ii", 0.12, -0.35, 2.00),
    ("immune", 0.06, -0.80, 2.00),
    ("apoptosis", 0.07, -1.00, 2.00),
    ("akt", -0.07, -0.70, 2.00),
    ("translation", -0.04, -0.80, 2.00),
    ("bypass", -0.10, -1.00, 2.00),
)


# (module, binary gate, extra slope, lower bound, upper bound).
CONTEXT = (
    ("her2_abundance", "HER2", 0.34, -0.60, 2.50),
    ("her2_abundance", "arm_N", 0.10, -0.60, 2.50),
    ("her2_abundance", "arm_TDM1/P", 0.16, -0.60, 2.50),
    ("her2_activation", "HER2", 0.20, -0.60, 2.00),
    ("pan_her", "arm_N", 0.18, -0.75, 2.00),
    ("mhc_ii", "arm_Pembro", 0.42, -0.35, 2.00),
    ("immune", "arm_Pembro", 0.12, -0.80, 2.00),
    ("stat1", "arm_Pembro", 0.10, -1.00, 2.00),
    ("akt", "arm_MK-2206", 0.38, -0.70, 2.00),
    ("proliferation", "HR", 0.10, -0.80, 2.00),
    ("replication_stress", "arm_VC", 0.10, -1.00, 2.00),
)


def build(features, classes):
    """Return the five arrays for a fixed 64-unit ReLU model."""
    if len(features) != 149 or len(set(features)) != 149:
        raise ValueError("Expected 149 distinct feature names")
    if len(classes) != 2 or set(classes) != {"no_pCR", "pCR"}:
        raise ValueError("Expected the no_pCR and pCR classes")
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    intercept = -1.05
    hidden_rows, hidden_biases, hidden_slopes = [], [], []

    def row(terms):
        result = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            result[idx[name]] = value
        return result

    def hidden(terms, bias, slope):
        hidden_rows.append(row(terms))
        hidden_biases.append(float(bias))
        hidden_slopes.append(float(slope))

    # Approximate clinical response priors, deliberately rounded and not fitted
    # to the supplied prevalence. They describe the assigned regimen only.
    linear += row({
        "HR": -1.05,
        "HER2": 0.65,
        "arm_Control": 0.00,
        "arm_VC": 0.90,
        "arm_AMG-386": 0.15,
        "arm_MK-2206": 0.75,
        "arm_N": 0.05,
        "arm_Pembro": 1.25,
        "arm_Pertuzumab": 0.85,
        "arm_TDM1/P": 0.80,
    })
    # ReLU implements exact conjunctions on the binary clinical inputs.
    hidden({"HR": 1.0, "HER2": 1.0}, -1.0, 0.35)
    hidden({"arm_VC": 1.0, "HR": 1.0}, -1.0, -0.60)
    hidden({"arm_AMG-386": 1.0, "HER2": 1.0}, -1.0, 0.10)
    hidden({"arm_MK-2206": 1.0, "HR": 1.0, "HER2": -1.0}, -1.0, -0.55)
    hidden({"arm_N": 1.0, "HER2": 1.0}, -1.0, 0.60)
    hidden({"arm_Pembro": 1.0, "HR": 1.0}, -1.0, -0.10)

    def bounded(module, slope, low, high, gate=None):
        nonlocal intercept
        terms = dict(MODULES[module])
        center = sum(value * MEDIANS[name] for name, value in terms.items())
        if gate is None:
            # clip(z, low, high) = low + ReLU(z-low) - ReLU(z-high).
            intercept += slope * low
            hidden(terms, -center - low, slope)
            hidden(terms, -center - high, -slope)
        else:
            # With gate=1, the same clipping formula applies. With gate=0,
            # both hinges are off over the described assay range. The 64-SD
            # offset exceeds the supplied maximum (16.45) by a wide margin.
            # Every module is a convex average; no nested nonlinearities occur.
            offset = 64.0
            terms[gate] = offset
            linear[idx[gate]] += slope * low
            hidden(terms, -center - low - offset, slope)
            hidden(terms, -center - high - offset, -slope)

    for module, slope, low, high in COMMON:
        bounded(module, slope, low, high)
    for module, gate, slope, low, high in CONTEXT:
        bounded(module, slope, low, high, gate=gate)

    if len(hidden_rows) != 64:
        raise ValueError("The specified model must have exactly 64 hidden units")

    # Symmetric logits preserve the hand-authored score as logits[pCR] minus
    # logits[no_pCR], independently of the order of the supplied class names.
    polarity = np.array([0.5 if name == "pCR" else -0.5 for name in classes])
    return {
        "W0": polarity[:, None] * linear[None, :],
        "b": polarity * intercept,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": polarity[:, None] * np.asarray(hidden_slopes, dtype=np.float64)[None, :],
    }
