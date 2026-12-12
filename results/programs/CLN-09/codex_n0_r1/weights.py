"""Hand-specified pretreatment pCR score; no estimation or patient data.

All numbers are biological priors, except the endpoint medians copied from
TASK.md.  The median is an origin, not a missingness indicator.  Related
endpoints are averaged before their contribution is capped.
"""

import numpy as np


# Each term is (feature, share of the pathway signal, supplied median).
# Each effect is (score coefficient, gate); None means every patient.
# A gate is (binary feature, required value). All shares sum to one.
SIGNALS = (
    (
        "estrogen_receptor",
        (("Estrogen.Rec.alpha.total", 0.85, -0.16),
         ("Estrogen.Rec.alpha.S118", 0.15, -0.11)),
        (-1.20, 1.80),
        ((-0.60, None),),
    ),
    (
        "androgen_receptor",
        (("Androgen.Rec.total", 1.00, -0.33),),
        (-0.60, 1.60),
        ((-0.14, None), (-0.06, ("HR", 0))),
    ),
    (
        "luminal_differentiation",
        (("Cyclin.D1.total", 0.70, -0.26),
         ("STAT5.Y694", 0.30, -0.28)),
        (-0.80, 1.60),
        ((-0.10, None),),
    ),
    (
        "proliferation",
        (("Ki67.total", 0.45, -0.36),
         ("Cyclin.B1.total", 0.25, -0.30),
         ("Cyclin.A2.total", 0.15, -0.19),
         ("Histone.H3.S10", 0.10, -0.13),
         ("Aurora.A.T288.B.T232.C.T198", 0.05, -0.23)),
        (-0.70, 1.80),
        ((0.70, None), (0.15, ("HR", 1))),
    ),
    (
        "her2_abundance",
        (("ERBB2.total", 1.00, -0.43),),
        (-0.70, 2.00),
        ((0.50, ("HER2", 1)),
         (0.12, ("arm_N", 1)),
         (0.12, ("arm_TDM1/P", 1))),
    ),
    (
        "her2_her3_activation",
        (("ERBB2.Y1248", 0.65, -0.30),
         ("ERBB2.Y877", 0.20, -0.11),
         ("ERBB3.Y1289", 0.15, -0.30)),
        (-0.70, 1.80),
        ((0.18, ("HER2", 1)), (0.23, ("arm_N", 1))),
    ),
    (
        "egfr_activation",
        (("EGFR.Y1068", 0.45, -0.31),
         ("EGFR.Y1173", 0.35, -0.31),
         ("EGFR.Y1148", 0.10, -0.08),
         ("EGFR.total", 0.10, -0.21)),
        (-0.60, 1.80),
        ((0.15, ("arm_N", 1)),),
    ),
    (
        "akt_activation",
        (("AKT.S473", 0.50, -0.39),
         ("AKT.T308", 0.35, -0.35),
         ("FOXO1.T24.FOXO3a.T32", 0.15, -0.23)),
        (-0.80, 1.80),
        ((-0.08, None), (0.45, ("arm_MK-2206", 1))),
    ),
    (
        "pi3k_mtor_output",
        (("PI3K.p85.Y458.p55.Y199", 0.15, -0.17),
         ("mTOR.S2448", 0.20, -0.15),
         ("S6RP.S240.S244", 0.25, -0.30),
         ("p70S6K.T389", 0.20, -0.24),
         ("X4EBP1.S65", 0.20, -0.21)),
        (-0.80, 1.60),
        ((-0.05, None), (0.15, ("arm_MK-2206", 1))),
    ),
    (
        "mapk_bypass",
        (("ERK1.2.T202.Y204", 0.60, -0.30),
         ("MEK1.2.S217.S221", 0.40, -0.27)),
        (-1.00, 1.60),
        ((-0.04, None), (-0.10, ("arm_MK-2206", 1))),
    ),
    (
        "invasion_and_bypass",
        (("RTK.ROR1.total", 0.40, -0.11),
         ("MET.Y1234.Y1235", 0.30, -0.12),
         ("FAK.Y576.Y577", 0.30, -0.18)),
        (-1.00, 1.60),
        ((-0.14, None),),
    ),
    (
        "interferon_associated_signalling",
        (("STAT1.Y701", 0.70, -0.17),
         ("JAK2.Y1007", 0.15, -0.17),
         ("TYK2.Y1054.Y1055", 0.15, -0.34)),
        (-0.80, 1.60),
        ((0.16, None), (0.14, ("arm_Pembro", 1))),
    ),
    (
        "epithelial_mhc_ii",
        (("HLA.DR.total", 0.65, -0.22),
         ("HLA.DR.DP.DQ.DX.total", 0.35, -0.37)),
        (-0.25, 2.00),
        ((0.08, None), (0.60, ("arm_Pembro", 1))),
    ),
    (
        "pd_l1",
        (("PDL1..E1L3N.", 0.35, -0.26),
         ("PDL1..22C3.", 0.20, -0.25),
         ("PDL1..28.8.", 0.20, -0.19),
         ("PDL1..Atezolizumab.", 0.15, -0.20),
         ("PDL1..SP142.", 0.10, -0.25)),
        (-0.80, 1.60),
        ((0.04, None), (0.10, ("arm_Pembro", 1))),
    ),
    (
        "t_cell_associated_signal",
        (("CD3.epsilon", 0.45, -0.27),
         ("CD3.zeta", 0.35, -0.27),
         ("ZAP70.Y319.SYK.Y352", 0.20, -0.12)),
        (-0.80, 1.60),
        ((0.06, None), (0.10, ("arm_Pembro", 1))),
    ),
    (
        "apoptotic_turnover",
        (("PARP..cleaved.D214", 0.40, -0.22),
         ("Caspase.7..cleaved.D198", 0.30, -0.20),
         ("Caspase.3..cleaved.D175", 0.15, -0.26),
         ("Caspase.9..cleaved.D330", 0.15, -0.19)),
        (-0.80, 1.60),
        ((0.08, None),),
    ),
    (
        "replication_stress",
        (("CHK1.S345", 0.45, -0.22),
         ("ATR.S428", 0.20, -0.09),
         ("CHK2.S33.S35", 0.20, -0.24),
         ("H2A.X.S139", 0.15, -0.28)),
        (-1.00, 1.60),
        ((0.07, None), (0.08, ("arm_VC", 1))),
    ),
    (
        "pten_abundance",
        (("PTEN.total", 1.00, 0.04),),
        (-1.00, 1.50),
        ((0.08, ("HER2", 1)),),
    ),
)


def build(features, classes):
    """Compile fixed rules into W0, b, W1, b1, W2, using numpy only."""
    if len(features) != 149 or len(set(features)) != 149:
        raise ValueError("Expected 149 distinct input features")
    if len(classes) != 2 or set(classes) != {"no_pCR", "pCR"}:
        raise ValueError("Expected the no_pCR and pCR classes")
    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -1.20

    # Reference scores at the supplied protein medians. These are deliberately
    # approximate priors, not fitted arm response rates or calibrated logits.
    for name, value in (
        ("HR", -0.85), ("HER2", 0.65),
        ("arm_VC", 1.05), ("arm_AMG-386", 0.15),
        ("arm_MK-2206", 0.70), ("arm_N", 0.05),
        ("arm_Pembro", 1.45), ("arm_Pertuzumab", 0.90),
        ("arm_TDM1/P", 0.85),
    ):
        linear[idx[name]] = value

    rows, offsets, outputs = [], [], []
    shared = {}

    def hinge(row, offset, coefficient):
        # Share identical units across general and arm-specific effects.
        key = tuple(row.tolist()) + (float(offset),)
        if key in shared:
            outputs[shared[key]] += coefficient
        else:
            shared[key] = len(rows)
            rows.append(row.copy())
            offsets.append(float(offset))
            outputs.append(float(coefficient))

    def categorical(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms:
            row[idx[name]] = value
        hinge(row, offset, coefficient)

    # With binary receptors and one-hot arms these ReLUs are exact conjunctions.
    categorical((("HR", 1), ("HER2", 1)), -1, 0.10)
    categorical((("HR", 1), ("arm_VC", 1)), -1, -0.90)
    categorical((("HR", 1), ("arm_MK-2206", 1), ("HER2", -1)),
                -1, -0.60)
    categorical((("HER2", 1), ("arm_MK-2206", 1)), -1, 0.05)
    categorical((("HER2", 1), ("arm_N", 1)), -1, 0.65)
    categorical((("HR", 1), ("arm_Pembro", 1)), -1, -0.30)

    for _name, terms, (low, high), effects in SIGNALS:
        row = np.zeros(len(features), dtype=np.float64)
        offset = 0.0
        for feature, share, median in terms:
            row[idx[feature]] += share
            offset -= share * median

        for coefficient, gate in effects:
            gate_row = np.zeros(len(features), dtype=np.float64)
            gate_offset = 1.0
            if gate is not None:
                feature, required = gate
                gate_row[idx[feature]] = 1.0 if required else -1.0
                gate_offset = 0.0 if required else 1.0

            # For a binary g, this identity holds for every real z:
            # g*clip(z, low, high)
            #   = relu(z-low) - relu(z-low-(high-low)*g) + low*g.
            # When g=0 both units coincide and cancel exactly. No large
            # switch constant, input-range assumption, or extra layer is used.
            width = high - low
            hinge(row, offset - low, coefficient)
            hinge(row - width * gate_row,
                  offset - low - width * gate_offset, -coefficient)
            linear += coefficient * low * gate_row
            intercept += coefficient * low * gate_offset

    active = [i for i, coefficient in enumerate(outputs) if coefficient != 0.0]
    if not 1 <= len(active) <= 64:
        raise ValueError("Hidden layer must have between 1 and 64 units")
    hidden = np.asarray(rows, dtype=np.float64)[active]
    hidden_bias = np.asarray(offsets, dtype=np.float64)[active]
    hidden_output = np.asarray(outputs, dtype=np.float64)[active]

    # Symmetric class logits make logits[pCR] - logits[no_pCR] the rule score.
    signs = np.asarray([0.5 if name == "pCR" else -0.5 for name in classes])
    return {
        "W0": signs[:, None] * linear[None, :],
        "b": signs * intercept,
        "W1": hidden,
        "b1": hidden_bias,
        "W2": signs[:, None] * hidden_output[None, :],
    }
