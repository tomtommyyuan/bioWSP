"""Hand-written pCR ranking model: subtype/arm priors and bounded pathways.

All coefficients are fixed biological judgments. No training, file access,
network access, subprocesses, randomness, or data-dependent parameter estimates
are used by build(). Unused endpoints have zero weight.
"""
import numpy as np


# Columns: HR-/HER2-, HR+/HER2-, HR-/HER2+, HR+/HER2+.
# Approximate regimen/subtype response priors, not estimates from this dataset.
# None denotes a receptor subtype ineligible for the arm.
ARM_PRIORS = {
    "arm_Control": (0.26, 0.14, 0.38, 0.23),
    "arm_VC": (0.51, 0.17, None, None),
    "arm_AMG-386": (0.32, 0.17, 0.46, 0.29),
    "arm_MK-2206": (0.43, 0.17, 0.62, 0.35),
    "arm_N": (0.23, 0.13, 0.56, 0.30),
    "arm_Pembro": (0.60, 0.30, None, None),
    "arm_Pertuzumab": (None, None, 0.71, 0.48),
    "arm_TDM1/P": (None, None, 0.64, 0.51),
}


# Training medians supplied in TASK.md, used solely to make an imputed
# endpoint contribute zero to its pathway (not estimated by this code).
MEDIANS = {
    "Estrogen.Rec.alpha.total": -0.16, "Estrogen.Rec.alpha.S118": -0.11,
    "Androgen.Rec.total": -0.33, "Androgen.Rec.S650": -0.37,
    "Ki67.total": -0.36, "Cyclin.B1.total": -0.30,
    "Cyclin.A2.total": -0.19, "Histone.H3.S10": -0.13,
    "Aurora.A.T288.B.T232.C.T198": -0.23,
    "ERBB2.total": -0.43, "ERBB2.Y1248": -0.30, "ERBB2.Y877": -0.11,
    "ERBB3.total": -0.16, "ERBB3.Y1289": -0.30,
    "EGFR.total": -0.21, "EGFR.Y1068": -0.31, "EGFR.Y1173": -0.31,
    "AKT.S473": -0.39, "AKT.T308": -0.35,
    "mTOR.S2448": -0.15, "S6RP.S240.S244": -0.30, "SGK.S78": -0.09,
    "STAT1.Y701": -0.17, "HLA.DR.total": -0.22,
    "HLA.DR.DP.DQ.DX.total": -0.37, "CD3.epsilon": -0.27, "CD3.zeta": -0.27,
    "PDL1..E1L3N.": -0.26, "PDL1..22C3.": -0.25,
    "PDL1..28.8.": -0.19, "PDL1..Atezolizumab.": -0.20,
    "PD1..Nivolumab.": -0.04, "PD1..Pembrolizumab.": -0.26,
    "ZAP70.Y319.SYK.Y352": -0.12,
    "PARP..cleaved.D214": -0.22, "Caspase.3..cleaved.D175": -0.26,
    "Caspase.7..cleaved.D198": -0.20, "Caspase.9..cleaved.D330": -0.19,
    "MET.Y1234.Y1235": -0.12, "FAK.Y576.Y577": -0.18,
    "STAT3.Y705": -0.12, "RTK.ROR1.total": -0.11,
    "E.cadherin.total": -0.20, "p53.S15": -0.32,
    "CHK1.S345": -0.22, "CHK2.S33.S35": -0.24, "ATM.S1981": -0.16,
}


def build(features, classes):
    if len(features) != 149 or len(set(features)) != 149:
        raise ValueError("Expected the 149 distinct named inputs.")
    if set(classes) != {"no_pCR", "pCR"} or len(classes) != 2:
        raise ValueError("Unexpected class names.")
    idx = {name: i for i, name in enumerate(features)}
    pos = classes.index("pCR")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    rows, biases, outputs = [], [], []

    def hidden(coefs, bias, output):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coef in coefs.items():
            row[idx[name]] = coef
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    # Each binary conjunction is one on its subtype/arm, zero on all others.
    for arm, probabilities in ARM_PRIORS.items():
        for subtype, probability in enumerate(probabilities):
            if probability is None:
                continue
            hr = subtype % 2
            her2 = subtype // 2
            hidden(
                {arm: 1.0, "HR": 2.0 * hr - 1.0, "HER2": 2.0 * her2 - 1.0},
                -float(hr + her2),
                float(np.log(probability / (1.0 - probability))),
            )

    def pathway(coefs, effect, gate=None, lower=-1.0, upper=2.0):
        # clip(z, lower, upper) = lower + relu(z-lower)-relu(z-upper).
        # z is a median-centered, weighted pathway average.
        shift = -sum(weight * MEDIANS[name] for name, weight in coefs.items())
        row = dict(coefs)
        if gate is None:
            b[pos] += effect * lower
        elif isinstance(gate, str):
            # A 64-SD margin switches off both hinges when the gate is zero.
            # This comfortably exceeds the endpoint ranges stated in TASK.md.
            row[gate] = row.get(gate, 0.0) + 64.0
            shift -= 64.0
            W0[pos, idx[gate]] += effect * lower
        else:
            # For the TNBC conjunction we use a zero lower bound.
            assert lower == 0.0
            for name, required in gate.items():
                row[name] = row.get(name, 0.0) + (64.0 if required else -64.0)
                if required:
                    shift -= 64.0
        hidden(row, shift - lower, effect)
        hidden(row, shift - upper, -effect)

    # Differentiated luminal/androgen signalling generally lowers cytotoxic pCR.
    pathway({"Estrogen.Rec.alpha.total": .85, "Estrogen.Rec.alpha.S118": .15}, -.70)
    pathway({"Androgen.Rec.total": .8, "Androgen.Rec.S650": .2}, -.28)
    pathway({"Ki67.total": .30, "Cyclin.B1.total": .35, "Cyclin.A2.total": .20,
             "Histone.H3.S10": .075, "Aurora.A.T288.B.T232.C.T198": .075}, .80)

    # HER2 abundance and activation matter most with an HER2-directed regimen.
    pathway({"ERBB2.total": 1.0}, .43, "HER2")
    pathway({"ERBB2.Y1248": .7, "ERBB2.Y877": .3}, .30, "HER2")
    pathway({"ERBB3.Y1289": .6, "ERBB3.total": .4}, .15, "HER2")
    pathway({"EGFR.total": .5, "EGFR.Y1068": .25, "EGFR.Y1173": .25},
            .15, {"HR": 0, "HER2": 0}, lower=0.0)

    akt = {"AKT.S473": .4, "AKT.T308": .35, "mTOR.S2448": .15, "S6RP.S240.S244": .1}
    # Active growth can mark cytotoxic vulnerability as well as survival signalling.
    pathway(akt, .20)
    pathway(akt, .20, "arm_MK-2206")
    pathway({"SGK.S78": 1.0}, -.20, "arm_MK-2206")

    # Epithelial MHC-II/STAT1 can capture immune activation; T-cell assays here
    # come from microdissected samples, so their weights are deliberately small.
    immune = {"STAT1.Y701": .45, "HLA.DR.total": .25,
              "HLA.DR.DP.DQ.DX.total": .15, "CD3.epsilon": .075, "CD3.zeta": .075}
    pathway(immune, .40)
    pathway(immune, .55, "arm_Pembro")
    pathway({"PDL1..E1L3N.": .35, "PDL1..22C3.": .25,
             "PDL1..28.8.": .20, "PDL1..Atezolizumab.": .20}, .25, "arm_Pembro")
    pathway({"PD1..Nivolumab.": .3, "PD1..Pembrolizumab.": .3,
             "ZAP70.Y319.SYK.Y352": .4}, .20, "arm_Pembro")

    pathway({"PARP..cleaved.D214": .3, "Caspase.3..cleaved.D175": .3,
             "Caspase.7..cleaved.D198": .2, "Caspase.9..cleaved.D330": .2}, .30)
    pathway({"MET.Y1234.Y1235": .5, "FAK.Y576.Y577": .25, "STAT3.Y705": .25},
            -.20, "HER2")
    pathway({"RTK.ROR1.total": .5, "E.cadherin.total": -.5}, -.16)

    # Weak damage/checkpoint signal: not a BRCA mutation or HRD test.
    damage = {"p53.S15": .3, "CHK1.S345": .25, "CHK2.S33.S35": .25, "ATM.S1981": .2}
    pathway(damage, .20)
    pathway(damage, .10, "arm_VC")
    pathway({"ERBB2.total": .4, "ERBB2.Y1248": .35, "EGFR.Y1068": .25},
            .15, "arm_N")

    W1 = np.stack(rows)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[pos] = np.asarray(outputs, dtype=np.float64)
    assert 1 <= len(rows) <= 64
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}

