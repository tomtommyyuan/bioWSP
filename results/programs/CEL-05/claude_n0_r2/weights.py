"""Hand-written marker-based classifier for 16 PBMC populations (Hao et al. 2021, level 2).

logits = W0 @ x + b   (linear model; no hidden layer)

Each class logit is a hand-chosen combination of "components" (weighted sums of log-normalised
marker genes).  Classes that are easily confused share components with identical coefficients so
that those parts cancel and only the discriminating markers decide between them:
  lineage  : T (CD3), alpha-beta TCR, NK, B, myeloid, pDC, cDC2
  T subsets: CD8-vs-CD4 axis, naive, memory, effector/cytotoxic, Treg, CD8-naive, MAIT, gamma-delta
  others   : CD14 vs CD16 monocyte, CD56bright vs CD56dim NK, naive vs memory B
No weight is fitted to data; every number below is a constant chosen from prior knowledge.
"""
import numpy as np

# ----------------------------------------------------------------------------------------------
# Components: {gene: weight}.  x values are ln(1 + 1e4 * count / total), ~1.1 for one UMI.
# ----------------------------------------------------------------------------------------------
COMP = {
    # ---------------- lineage ----------------
    "T_core": {"CD3D": 1.0, "CD3E": 1.0, "CD3G": 0.8, "CD2": 0.3},
    "AB": {"TRAC": 0.7, "TRBC1": 0.4, "TRBC2": 0.5, "CD5": 0.6, "CD6": 0.5},
    "NK_core": {"KLRF1": 1.0, "SH2D1B": 0.8, "NCR1": 0.8, "KIR2DL1": 0.4, "KIR2DL3": 0.4,
                "KIR3DL1": 0.4, "KIR2DL4": 0.4, "KIR3DL2": 0.3, "FCER1G": 0.6, "TYROBP": 0.4,
                "IL2RB": 0.3},
    "B_core": {"MS4A1": 1.0, "CD79A": 0.8, "CD79B": 0.6, "BANK1": 0.6, "CD19": 0.6, "CD22": 0.6,
               "VPREB3": 0.4, "TNFRSF13C": 0.5, "FCRLA": 0.5, "BLK": 0.5, "PAX5": 0.6,
               "FCRL1": 0.4, "CD72": 0.3},
    "Myeloid": {"LYZ": 0.5, "CST3": 0.5, "CTSS": 0.4, "AIF1": 0.5, "LST1": 0.5, "FCER1G": 0.3,
                "TYROBP": 0.3, "PSAP": 0.3, "SPI1": 0.6, "CD68": 0.4, "MNDA": 0.4, "FCN1": 0.4,
                "S100A9": 0.3, "CSTA": 0.3, "SERPINA1": 0.4, "MS4A6A": 0.4, "CPVL": 0.4,
                "TYMP": 0.3},
    "pDC_core": {"LILRA4": 1.2, "CLEC4C": 1.2, "IL3RA": 0.8, "SERPINF1": 0.6, "PTCRA": 0.8,
                 "LAMP5": 0.6, "SCT": 0.6, "TCF4": 0.6, "PLD4": 0.6, "ITM2C": 0.4, "IRF7": 0.3,
                 "MZB1": 0.4, "JCHAIN": 0.4, "SMPD3": 0.5, "TPM2": 0.4, "CUX2": 0.5,
                 "PPP1R14B": 0.3, "DERL3": 0.4},
    "DC2_core": {"CD1C": 1.2, "FCER1A": 1.2, "CLEC10A": 1.2, "HLA-DQA1": 0.5, "HLA-DQB1": 0.4,
                 "ENHO": 0.6, "PKIB": 0.6, "NDRG2": 0.5, "CD1E": 0.8, "FLT3": 0.5},
    # ---------------- monocytes ----------------
    "CD14sp": {"S100A8": 0.6, "S100A12": 0.8, "VCAN": 1.0, "CD14": 1.0, "CSF3R": 0.6,
               "FCN1": 0.4, "MNDA": 0.4, "CD36": 0.6, "LYZ": 0.3, "S100A9": 0.3, "MS4A6A": 0.3,
               "CYP1B1": 0.4, "LGALS2": 0.3},
    "CD16sp": {"FCGR3A": 1.0, "MS4A7": 1.0, "CDKN1C": 1.0, "HES4": 0.8, "RHOC": 0.6,
               "TCF7L2": 0.6, "CSF1R": 0.5, "LYPD2": 0.8, "VMO1": 0.8, "SIGLEC10": 0.6,
               "C1QA": 0.5, "C1QB": 0.4, "CX3CR1": 0.3, "IFITM3": 0.3, "LST1": 0.2},
    # ---------------- T-cell subsets ----------------
    # CD8 (+) versus CD4 (-) axis
    "D48": {"CD8A": 1.0, "CD8B": 1.2, "CD4": -0.8, "CD40LG": -0.8},
    "Nv": {"CCR7": 0.8, "LEF1": 0.7, "SELL": 0.6, "NOSIP": 0.4, "PIK3IP1": 0.4, "LRRN3": 0.6,
           "ACTN1": 0.5, "FHIT": 0.4, "TCF7": 0.3},
    "Mm": {"ANXA1": 0.4, "S100A4": 0.4, "S100A11": 0.3, "IL32": 0.3, "ITGB1": 0.5, "AQP3": 0.3,
           "TIMP1": 0.3, "LGALS1": 0.3, "CRIP1": 0.3, "AHNAK": 0.3, "KLRB1": 0.3},
    "Ef": {"GZMK": 0.6, "GZMA": 0.5, "CCL5": 0.5, "NKG7": 0.4, "CST7": 0.5, "CCL4": 0.3,
           "GZMH": 0.5, "PRF1": 0.4, "GNLY": 0.3, "GZMB": 0.3, "KLRG1": 0.4, "HOPX": 0.3,
           "KLRD1": 0.4, "FGFBP2": 0.3},
    # strong cytotoxic programme: CD8 TEM (and NK) >> CD4 TEM, which is mostly GZMK+ only
    "CTL": {"GZMH": 0.5, "GNLY": 0.3, "GZMB": 0.4, "PRF1": 0.3, "FGFBP2": 0.4, "NKG7": 0.3,
            "KLRD1": 0.3},
    "Treg_sp": {"FOXP3": 1.5, "RTKN2": 1.2, "IL2RA": 1.0, "CTLA4": 0.8, "IKZF2": 0.8,
                "FCRL3": 0.6, "TIGIT": 0.5, "IL7R": -0.4},
    "CD8N_sp": {"CD248": 1.0, "LINC02446": 1.0, "S100B": 0.8, "NELL2": 0.5, "APBA2": 0.6,
                "RGS10": 0.3, "OXNAD1": 0.4},
    "MAIT_sp": {"SLC4A10": 1.5, "TRAV1-2": 1.5, "KLRB1": 0.8, "NCR3": 0.5, "ZBTB16": 0.8,
                "RORC": 0.8, "IL23R": 0.8, "PRSS35": 0.8, "CXCR6": 0.4, "CCR6": 0.4,
                "IL18RAP": 0.4, "ME1": 0.3, "DPP4": 0.3, "RBM24": 0.6, "COLQ": 0.6},
    "gd_sp": {"TRDC": 1.0, "TRGC1": 1.2, "TRGC2": 0.8, "TRDV2": 1.5, "TRGV9": 1.5, "TRDV1": 1.2,
              "TRDV3": 1.0, "TRGV2": 0.6, "TRGV3": 0.6, "TRGV4": 0.6, "TRGV5": 0.6,
              "TRGV8": 0.6, "TRGV10": 0.6, "CD8B": -0.8},
    # ---------------- NK subsets ----------------
    "NKdim_sp": {"FCGR3A": 0.8, "FGFBP2": 0.6, "SPON2": 0.6, "MYOM2": 0.8, "CX3CR1": 0.3,
                 "PRSS23": 0.4, "S1PR5": 0.4, "KIR2DL1": 0.5, "KIR3DL1": 0.5, "KIR2DL3": 0.5,
                 "GZMB": 0.3, "PRF1": 0.3},
    "NKbr_sp": {"XCL1": 1.0, "XCL2": 1.0, "SPINK2": 1.2, "KLRC1": 0.6, "NCAM1": 1.0, "GZMK": 0.8,
                "SELL": 0.6, "TCF7": 0.5, "SPTSSB": 0.8, "PPP1R9A": 0.8, "TNFRSF11A": 0.8,
                "KIT": 0.8, "GPR183": 0.4, "IL7R": 0.3, "CD44": 0.2, "LTB": 0.3, "CAPG": 0.3,
                "COTL1": 0.2},
    # ---------------- B subsets ----------------
    "Bnaive_sp": {"TCL1A": 1.0, "IGHD": 1.0, "FCER2": 0.8, "IL4R": 0.6, "PLPP5": 0.6,
                  "YBX3": 0.3, "BACH2": 0.3},
    "Bmem_sp": {"TNFRSF13B": 1.0, "CD27": 0.8, "AIM2": 0.8, "SSPN": 0.8, "COCH": 0.8,
                "TEX9": 0.6, "IGHA1": 0.8, "IGHA2": 0.8, "IGHG1": 0.8, "IGHG2": 0.8,
                "IGHG3": 0.8, "IGHG4": 0.6, "ITGB1": 0.4, "CRIP1": 0.4, "FCRL5": 0.5,
                "ITGAX": 0.4, "SCIMP": 0.4, "ZBTB32": 0.4},
}

# T-lineage base shared by all alpha-beta T classes
_TAB = {"T_core": 1.0, "AB": 0.8}
_NONT = {"T_core": -0.5}
_NKLIN = {"NK_core": 1.5, "Ef": 1.0, "Mm": 0.5, "T_core": -1.5, "AB": -1.0}

# class -> ({component: coefficient}, bias)
CLASS_DEF = {
    "B_naive":       ({"B_core": 1.5, "Bnaive_sp": 1.0, "Myeloid": -0.3, **_NONT}, 0.0),
    "B_memory":      ({"B_core": 1.5, "Bmem_sp": 1.0, "Myeloid": -0.3, **_NONT}, 0.5),
    "CD14_monocyte": ({"Myeloid": 1.0, "CD14sp": 1.0, **_NONT}, 0.0),
    "CD16_monocyte": ({"Myeloid": 1.0, "CD16sp": 1.0, **_NONT}, 0.0),
    "NK_CD56dim":    ({**_NKLIN, "NKdim_sp": 1.0}, 0.0),
    "NK_CD56bright": ({**_NKLIN, "NKbr_sp": 1.0}, -4.0),
    "cDC2":          ({"Myeloid": 0.8, "DC2_core": 1.5, **_NONT}, 0.0),
    "pDC":           ({"pDC_core": 1.5, **_NONT}, 0.0),
    "CD4_naive_T":   ({**_TAB, "Nv": 1.0, "Mm": -0.5, "Ef": -0.5}, 0.0),
    "CD4_TCM":       ({**_TAB, "Nv": 0.4, "Mm": 0.6, "Ef": -0.6}, -0.3),
    "CD4_TEM":       ({**_TAB, "Nv": -0.3, "Mm": 0.5, "Ef": 1.0}, -1.0),
    "Treg":          ({**_TAB, "Nv": 0.5, "Mm": 0.5, "Ef": -0.6, "Treg_sp": 1.0}, -2.5),
    "CD8_naive_T":   ({**_TAB, "D48": 1.5, "Nv": 1.0, "Mm": -0.5, "Ef": -0.5, "CD8N_sp": 0.6}, -2.2),
    "CD8_TEM":       ({**_TAB, "D48": 1.5, "Nv": -0.3, "Mm": 0.5, "Ef": 1.0, "CTL": 0.5}, -3.7),
    "MAIT":          ({**_TAB, "D48": 0.5, "MAIT_sp": 1.0, "Nv": -0.3, "Mm": 0.5, "Ef": 1.0}, -4.5),
    "gamma_delta_T": ({"T_core": 1.0, "AB": 0.2, "gd_sp": 1.0, "Nv": -0.3, "Mm": 0.5, "Ef": 1.0}, -3.0),
}


def class_gene_weights():
    """Return {class: {gene: weight}} and {class: bias} (pure function of the constants above)."""
    out, bias = {}, {}
    for c, (coefs, b) in CLASS_DEF.items():
        w = {}
        for comp, a in coefs.items():
            for g, v in COMP[comp].items():
                w[g] = w.get(g, 0.0) + a * v
        out[c], bias[c] = w, b
    return out, bias


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    gw, bias = class_gene_weights()
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for k, c in enumerate(classes):
        for g, v in gw[c].items():
            if g in idx:
                W0[k, idx[g]] += v
        b[k] = bias[c]
    return {"W0": W0, "b": b}
