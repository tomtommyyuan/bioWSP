"""Hand-written lineage evidence from promoter methylation; no fitting.

All reference values below are transcribed from the unlabeled table in TASK.md.
The signatures, coefficients, thresholds, gains, and caps are biological rules.
"""

import numpy as np


# Gene, first percentile, median.  A minimum scale of 0.30 prevents tiny
# differences at nearly constitutively unmethylated promoters being magnified.
_REFERENCE_TEXT = """
FABP4 0.05 0.73
CD300LG 0.12 0.38
RBP7 0.04 0.14
AGER 0.48 0.81
ALPP 0.48 0.80
MS4A15 0.31 0.67
SFTPC 0.24 0.75
SFTPA1 0.07 0.74
SFTPA2 0.21 0.70
MS4A1 0.05 0.70
FCRL1 0.07 0.50
VPREB3 0.40 0.88
SEMG2 0.57 0.87
CYP4F8 0.16 0.57
SEMG1 0.13 0.50
MRGPRX3 0.33 0.60
MMP10 0.03 0.25
LALBA 0.63 0.84
BTN1A1 0.67 0.89
IFNL2 0.53 0.79
IFNL3 0.48 0.82
MYBPC3 0.05 0.80
TECRL 0.05 0.74
TNNT2 0.05 0.56
UGT2B28 0.16 0.81
CHST4 0.03 0.27
CDHR4 0.41 0.75
CROCC2 0.06 0.57
DNAH5 0.27 0.66
UPK1A 0.23 0.74
CYP2A13 0.42 0.68
FXYD4 0.41 0.84
AQP2 0.70 0.87
AQP8 0.04 0.76
MS4A12 0.52 0.82
CD177 0.12 0.49
TMEM207 0.28 0.90
SELE 0.23 0.81
INSL5 0.36 0.84
LCN15 0.25 0.77
PYY 0.21 0.44
GYPB 0.60 0.87
SLC4A1 0.56 0.81
OR14I1 0.45 0.71
AMY2A 0.09 0.89
CELA2B 0.06 0.91
CELA3A 0.03 0.86
CLDN19 0.12 0.73
CCL11 0.36 0.72
VEGFD 0.23 0.61
GKN1 0.14 0.59
ATP4B 0.55 0.84
GHRL 0.08 0.72
PAEP 0.54 0.80
MMP26 0.18 0.48
ANGPTL6 0.06 0.74
MBL2 0.43 0.85
CYP8B1 0.11 0.85
CCL16 0.09 0.91
CRYBB1 0.50 0.72
IBSP 0.21 0.55
TREM2 0.18 0.75
MEPE 0.61 0.91
GRIP1 0.08 0.65
MUC2 0.36 0.81
CLCA1 0.42 0.80
DEFA4 0.42 0.80
DEFA3 0.45 0.83
DEFA1B 0.28 0.80
CD1E 0.07 0.34
TRAF1 0.02 0.78
MMRN1 0.03 0.59
UPK3B 0.05 0.53
P2RY12 0.11 0.83
SMIM35 0.06 0.85
MUC7 0.36 0.64
RLBP1 0.30 0.78
RGR 0.06 0.62
NCR1 0.11 0.40
FGFBP2 0.25 0.53
SH2D1B 0.65 0.86
PCDH15 0.03 0.19
OPALIN 0.29 0.78
MOG 0.34 0.81
ST18 0.17 0.83
UCMA 0.32 0.68
INS 0.28 0.78
PPY 0.71 0.86
SLC30A8 0.03 0.81
KCNMB1 0.04 0.44
IGLV1-50 0.43 0.65
IGKV1D-13 0.53 0.85
IGHV2-70 0.38 0.60
KLK3 0.42 0.66
ACP3 0.04 0.39
KLK2 0.53 0.74
FABP6 0.56 0.75
MEP1B 0.16 0.77
RBP2 0.22 0.94
SLC22A6 0.35 0.73
CLTRN 0.04 0.47
SLC22A12 0.37 0.71
S100B 0.05 0.63
OVGP1 0.35 0.67
OBP2A 0.33 0.71
SCGB1D1 0.34 0.62
CA6 0.68 0.93
SMR3B 0.24 0.75
PRB3 0.62 0.88
MYL1 0.56 0.81
MYH2 0.20 0.58
MYOG 0.60 0.86
LCE2B 0.40 0.69
IGFL1 0.34 0.62
KPRP 0.31 0.60
TRBV6-5 0.42 0.75
TRBV6-6 0.16 0.81
TRAV13-1 0.57 0.78
DEFA6 0.43 0.83
DEFA5 0.44 0.74
ITLN2 0.59 0.80
LILRA4 0.46 0.77
PTCRA 0.27 0.82
PLD4 0.15 0.85
CPA3 0.42 0.88
TPSAB1 0.33 0.65
TPSB2 0.51 0.74
FPR2 0.37 0.63
LILRA5 0.32 0.57
LIPN 0.18 0.82
"""

_REFERENCE = {
    gene: (float(low), float(median))
    for gene, low, median in (
        line.split() for line in _REFERENCE_TEXT.strip().splitlines()
    )
}

# Each tuple is (name, lineage, threshold, strength, cap, gene coefficients).
# Coefficients can sum above one when a group covers alternative subtypes.
# Uncapped groups have a modest natural maximum on methylation inputs [0, 1].
# Capped groups spend a second ReLU to limit extreme or redundant evidence.
_SIGNATURES = (
    ("alveolar_type_1", "epithelial", 0.30, 2.3, 1.2,
     {"AGER": 0.40, "ALPP": 0.24, "MS4A15": 0.36}),
    ("alveolar_type_2", "epithelial", 0.30, 2.5, None,
     {"SFTPC": 0.40, "SFTPA1": 0.35, "SFTPA2": 0.25}),
    ("hepatocyte", "epithelial", 0.25, 2.5, None,
     {"CYP8B1": 0.40, "CCL16": 0.40, "MBL2": 0.20}),
    ("pancreatic_acinar", "epithelial", 0.28, 2.5, None,
     {"AMY2A": 0.25, "CELA2B": 0.35, "CELA3A": 0.40}),
    ("intestinal_absorption", "epithelial", 0.30, 2.2, 1.2,
     {"AQP8": 0.65, "MS4A12": 0.35, "MEP1B": 0.30,
      "RBP2": 0.35, "FABP6": 0.20}),
    ("intestinal_goblet_and_paneth", "epithelial", 0.35, 2.1, 1.2,
     {"MUC2": 0.50, "CLCA1": 0.50, "DEFA5": 0.35,
      "DEFA6": 0.35, "ITLN2": 0.20, "TMEM207": 0.20}),
    ("renal_tubular", "epithelial", 0.28, 2.0, 1.2,
     {"SLC22A6": 0.40, "CLTRN": 0.40, "SLC22A12": 0.20,
      "FXYD4": 0.40, "AQP2": 0.20, "CLDN19": 0.30}),
    ("urothelial_and_ductal", "epithelial", 0.27, 2.1, 1.2,
     {"UPK1A": 0.60, "UPK3B": 0.45, "UGT2B28": 0.55,
      "CHST4": 0.10}),
    ("keratinocyte", "epithelial", 0.30, 2.4, 1.2,
     {"KPRP": 0.30, "LIPN": 0.35, "LCE2B": 0.25,
      "IGFL1": 0.10, "MRGPRX3": 0.20, "MMP10": 0.10}),
    ("mammary", "epithelial", 0.22, 1.8, 1.0,
     {"LALBA": 0.40, "BTN1A1": 0.40, "IFNL2": 0.25,
      "IFNL3": 0.25}),
    ("prostate_and_seminal", "epithelial", 0.30, 2.1, 1.2,
     {"KLK3": 0.35, "ACP3": 0.40, "KLK2": 0.25,
      "SEMG1": 0.20, "SEMG2": 0.15, "CYP4F8": 0.20}),
    ("ciliated_and_airway", "epithelial", 0.30, 2.1, 1.2,
     {"CDHR4": 0.40, "CROCC2": 0.30, "DNAH5": 0.30,
      "CYP2A13": 0.35}),
    ("gastric", "epithelial", 0.25, 2.0, 1.2,
     {"GKN1": 0.75, "ATP4B": 0.45}),
    ("salivary_and_secretory", "epithelial", 0.30, 1.9, 1.2,
     {"MUC7": 0.35, "SMR3B": 0.40, "PRB3": 0.25,
      "CA6": 0.20, "SCGB1D1": 0.25, "OBP2A": 0.15}),
    ("endometrial_and_oviduct", "epithelial", 0.30, 1.8, 1.1,
     {"PAEP": 0.40, "MMP26": 0.50, "OVGP1": 0.45}),

    # FABP4 alone cannot distinguish fat from some capillary endothelium.
    # SELE and MMRN1 provide separate vascular support; CD300LG is shared.
    ("vascular", "endothelial", 0.22, 3.0, None,
     {"SELE": 0.55, "MMRN1": 0.35, "CD300LG": 0.25}),
    ("microvascular", "endothelial", 0.32, 1.8, None,
     {"CD300LG": 0.65, "MMRN1": 0.45, "RBP7": 0.20}),

    ("b_cell", "lymphoid", 0.22, 2.7, None,
     {"MS4A1": 0.40, "FCRL1": 0.35, "VPREB3": 0.25}),
    ("t_cell", "lymphoid", 0.20, 2.7, None,
     {"TRBV6-5": 0.30, "TRBV6-6": 0.50, "TRAV13-1": 0.20}),
    ("nk_and_cytotoxic", "lymphoid", 0.23, 2.6, 1.2,
     {"NCR1": 0.50, "FGFBP2": 0.35, "SH2D1B": 0.15}),
    ("immunoglobulin", "lymphoid", 0.30, 1.7, 1.0,
     {"IGLV1-50": 0.35, "IGHV2-70": 0.35, "IGKV1D-13": 0.30}),

    # CD177 is also an intestinal epithelial marker, so it is only support.
    # DEFA1/3/4 and DEFA5/6 are deliberately assigned to different lineages.
    ("granulocyte", "myeloid", 0.25, 2.7, 1.2,
     {"DEFA4": 0.30, "DEFA3": 0.25, "DEFA1B": 0.30,
      "CD177": 0.15}),
    ("monocyte", "myeloid", 0.22, 2.6, 1.2,
     {"FPR2": 0.50, "LILRA5": 0.50}),
    ("macrophage", "myeloid", 0.28, 2.5, None,
     {"TREM2": 0.80, "CRYBB1": 0.20}),
    ("microglia", "myeloid", 0.30, 2.3, None,
     {"P2RY12": 0.55, "SMIM35": 0.45}),
    ("erythroid", "myeloid", 0.25, 2.6, 1.2,
     {"GYPB": 0.60, "SLC4A1": 0.40}),
    ("dendritic", "myeloid", 0.32, 2.1, 1.1,
     {"LILRA4": 0.40, "PTCRA": 0.25, "PLD4": 0.35,
      "CD1E": 0.10, "TRAF1": 0.10}),
    ("mast", "myeloid", 0.30, 1.9, 1.1,
     {"CPA3": 0.45, "TPSAB1": 0.30, "TPSB2": 0.25}),

    ("adipocyte", "mesenchymal", 0.28, 2.4, None,
     {"FABP4": 1.0}),
    ("fibroblast", "mesenchymal", 0.23, 2.6, 1.2,
     {"CCL11": 0.55, "VEGFD": 0.45}),
    ("smooth_muscle", "mesenchymal", 0.28, 2.7, None,
     {"KCNMB1": 1.0}),
    ("osteoblast_and_stellate", "mesenchymal", 0.30, 2.0, 1.1,
     {"UCMA": 0.55, "IBSP": 0.20, "ANGPTL6": 0.50}),

    ("oligodendrocyte", "neural", 0.23, 2.8, None,
     {"OPALIN": 0.35, "MOG": 0.35, "ST18": 0.30}),
    # GRIP1 is the principal neuronal anchor; the more ambiguous genes
    # only supplement it.  Constitutively low neuronal CGIs are omitted.
    ("neuron", "neural", 0.20, 2.7, 1.25,
     {"GRIP1": 0.70, "OR14I1": 0.35, "MEPE": 0.15}),
    ("glial_support", "neural", 0.35, 1.3, None,
     {"S100B": 0.70, "RGR": 0.30, "RLBP1": 0.20,
      "PCDH15": 0.15}),

    ("pancreatic_islet", "endocrine", 0.22, 3.1, 1.25,
     {"SLC30A8": 0.75, "INS": 0.45, "PPY": 0.10}),
    ("enteroendocrine", "endocrine", 0.25, 2.7, 1.2,
     {"INSL5": 0.40, "PYY": 0.45, "GHRL": 0.45,
      "LCN15": 0.15}),

    ("cardiomyocyte", "striated_muscle", 0.23, 3.0, None,
     {"MYBPC3": 0.35, "TECRL": 0.35, "TNNT2": 0.30}),
    ("skeletal_muscle", "striated_muscle", 0.20, 3.0, 1.25,
     {"MYL1": 0.30, "MYH2": 0.45, "MYOG": 0.25}),
)


def build(features, classes):
    """Return the fixed affine/ReLU model, respecting the supplied ordering.

    For each gene, d = (median - methylation) / max(median - p01, 0.30).
    Each signature adds strength * relu((sum(a*d) - threshold)/(1-threshold))
    to its lineage, optionally clipped to strength * cap.  The clipping is
    represented exactly by the difference of two ReLUs.
    """
    feature_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    if len(feature_index) != len(features) or len(class_index) != len(classes):
        raise ValueError("Feature and class names must be unique")

    required_classes = {signature[1] for signature in _SIGNATURES}
    if set(classes) != required_classes:
        raise ValueError("Expected the eight lineage classes from TASK.md")
    missing = set(_REFERENCE).difference(feature_index)
    if missing:
        raise ValueError("Missing promoter features: " + ", ".join(sorted(missing)))

    n_classes, n_features = len(classes), len(features)
    n_hidden = sum(1 + (s[4] is not None) for s in _SIGNATURES)
    if n_hidden > 64:
        raise ValueError("Hidden layer exceeds the task's 64-unit limit")

    W0 = np.zeros((n_classes, n_features), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    # A small fallback for heterogeneous epithelial types absent from the
    # panel; no prevalence-proportional prior against the rare lineages.
    b[class_index["epithelial"]] = 0.20
    W1 = np.zeros((n_hidden, n_features), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)
    W2 = np.zeros((n_classes, n_hidden), dtype=np.float64)

    unit = 0
    for _, lineage, threshold, strength, cap, genes in _SIGNATURES:
        intercept = -threshold
        for gene, coefficient in genes.items():
            low, median = _REFERENCE[gene]
            scale = max(median - low, 0.30)
            W1[unit, feature_index[gene]] = -coefficient / scale
            intercept += coefficient * median / scale
        b1[unit] = intercept
        output_gain = strength / (1.0 - threshold)
        W2[class_index[lineage], unit] = output_gain
        if cap is not None:
            W1[unit + 1] = W1[unit]
            b1[unit + 1] = intercept - cap * (1.0 - threshold)
            W2[class_index[lineage], unit + 1] = -output_gain
            unit += 2
        else:
            unit += 1

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
