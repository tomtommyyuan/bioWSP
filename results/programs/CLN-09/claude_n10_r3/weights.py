"""Hand-set model of pCR after neoadjuvant therapy in I-SPY2 (RPPA + receptor status + arm).

score = logit(pCR) built from three parts, all set by hand (no fitting):
  1. a prior log-odds of pCR for each receptor subtype x arm cell, from the published
     I-SPY2 results of each arm (hidden units that are exact 0/1 indicators of the cell);
  2. general protein terms for every patient (proliferation up, luminal/ER/AR down,
     immune activation up), with each feature capped at +CAP s.d. so a single spot in the
     long upper tail cannot dominate (w*min(x,CAP) = w*x - w*relu(x-CAP));
  3. context-specific protein terms that only act in one arm or in HER2+ patients
     (gated hidden units: relu(L(x) + D + C*(gate-1)) - D*gate is exactly L(x)*gate
     while |L(x)| < D).
"""
import numpy as np

CAP = 3.0
D = 40.0
C = 200.0
USE_PROTEINS = True


def _logit(p):
    return float(np.log(p / (1.0 - p)))


# prior pCR probability by subtype (HR+HER2-, HR-HER2-, HR+HER2+, HR-HER2+) and arm,
# taken from the I-SPY2 arm reports (estimated pCR rates of arm and control).
PRIOR = {
    "arm_Control":    (0.14, 0.24, 0.13, 0.30),
    "arm_VC":         (0.16, 0.51, 0.20, 0.30),   # HER2+ not open
    "arm_AMG-386":    (0.18, 0.33, 0.30, 0.45),
    "arm_MK-2206":    (0.15, 0.40, 0.33, 0.48),
    "arm_N":          (0.10, 0.28, 0.30, 0.56),
    "arm_Pembro":     (0.30, 0.60, 0.40, 0.50),   # HER2+ not open
    "arm_Pertuzumab": (0.20, 0.30, 0.45, 0.70),   # HER2- not open
    "arm_TDM1/P":     (0.20, 0.30, 0.45, 0.64),   # HER2- not open
}

# general protein terms (all patients), capped at CAP
GENERAL = {
    # proliferation / mitosis: chemotherapy (taxane, then AC) kills dividing cells
    "Ki67.total": 0.12,
    "Cyclin.B1.total": 0.10,
    "Cyclin.A2.total": 0.06,
    "PLK1.T210": 0.04,
    "Histone.H3.S10": 0.05,
    "Aurora.A.T288.B.T232.C.T198": 0.04,
    # luminal biology: ER-driven, slowly dividing tumours rarely reach pCR
    "Estrogen.Rec.alpha.total": -0.18,
    "Estrogen.Rec.alpha.S118": -0.06,
    "Androgen.Rec.total": -0.10,
    "Cyclin.D1.total": -0.06,
    # immune activation (TILs / interferon signalling) predicts pCR to chemotherapy
    "STAT1.Y701": 0.10,
    "HLA.DR.total": 0.08,
    "HLA.DR.DP.DQ.DX.total": 0.04,
    "CD3.epsilon": 0.05,
    "CD3.zeta": 0.04,
    "PD1..Pembrolizumab.": 0.04,
    "PDL1..22C3.": 0.04,
    # apoptosis readiness
    "Caspase.7..cleaved.D198": 0.03,
    "PARP..cleaved.D214": 0.03,
}

# context-specific linear terms; gate = (arm name or None, HER2 required: None/0/1)
CONTEXT = [
    # pembrolizumab: pre-existing immune infiltrate / PD-1 axis
    (("arm_Pembro", None), {
        "CD3.epsilon": 0.12, "CD3.zeta": 0.10, "PD1..Pembrolizumab.": 0.10,
        "PD1..Nivolumab.": 0.06, "PDL1..22C3.": 0.10, "PDL1..28.8.": 0.06,
        "PDL1..Atezolizumab.": 0.06, "PDL1..SP142.": 0.06, "PDL1..E1L3N.": 0.04,
        "HLA.DR.total": 0.10, "HLA.DR.DP.DQ.DX.total": 0.08, "STAT1.Y701": 0.10,
        "ZAP70.Y319.SYK.Y352": 0.06, "JAK1.Y1022.Y1023": 0.04,
    }),
    # HER2+ patients on any HER2-targeted regimen: HER2 addiction (amount and activity)
    ((None, 1), {
        "ERBB2.total": 0.15, "ERBB2.Y1248": 0.15, "ERBB2.Y877": 0.05,
        "ERBB3.Y1289": 0.04, "SHC.Y317": 0.04,
    }),
    # T-DM1 + pertuzumab: HER2-EGFR co-activation
    (("arm_TDM1/P", 1), {
        "EGFR.Y1068": 0.10, "EGFR.Y1173": 0.10, "EGFR.Y992": 0.05,
        "ERBB2.Y1248": 0.08,
    }),
    # neratinib (pan-HER TKI): HER2/EGFR/HER3 activity
    (("arm_N", None), {
        "ERBB2.Y1248": 0.08, "EGFR.Y1068": 0.06, "EGFR.Y1173": 0.06,
        "ERBB3.Y1289": 0.05,
    }),
    # MK-2206 (AKT inhibitor): AKT pathway activation
    (("arm_MK-2206", None), {
        "AKT.S473": 0.08, "AKT.T308": 0.08, "PTEN.total": -0.05,
    }),
    # veliparib + carboplatin: replication stress / DNA damage response
    (("arm_VC", None), {
        "H2A.X.S139": 0.05, "CHK1.S345": 0.05, "CHK2.S33.S35": 0.03,
        "Histone.H3.S10": 0.04,
    }),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    pos = list(classes).index("pCR")
    neg = 1 - pos
    hr, her2 = idx["HR"], idx["HER2"]

    w0 = np.zeros(nf)
    b0 = 0.0
    rows, b1, w2 = [], [], []

    def unit(row, bias, out):
        rows.append(row)
        b1.append(bias)
        w2.append(out)

    # 1. subtype x arm indicators
    for arm, probs in PRIOR.items():
        a = idx[arm]
        # (HR coef, HER2 coef, bias): relu(...) is 1 exactly in the cell
        cells = [(1, -1, -1), (-1, -1, 0), (1, 1, -2), (-1, 1, -1)]
        for (ch, ce, cb), p in zip(cells, probs):
            r = np.zeros(nf)
            r[hr], r[her2], r[a] = ch, ce, 1.0
            unit(r, float(cb), _logit(p))

    # 2. general capped terms
    for f, w in (GENERAL.items() if USE_PROTEINS else []):
        j = idx[f]
        w0[j] += w
        r = np.zeros(nf)
        r[j] = 1.0
        unit(r, -CAP, -w)

    # 3. gated context terms
    for (arm, need_her2), terms in (CONTEXT if USE_PROTEINS else []):
        g = np.zeros(nf)
        gb = 0.0
        n_cond = 0
        if arm is not None:
            g[idx[arm]] += 1.0
            n_cond += 1
        if need_her2 == 1:
            g[her2] += 1.0
            n_cond += 1
        gb = -(n_cond - 1)  # gate expression: 1 if all conditions hold, <=0 otherwise
        L = np.zeros(nf)
        for f, w in terms.items():
            L[idx[f]] += w
        # relu(L.x + D + C*(gate-1))
        unit(L + C * g, D + C * (gb - 1), 1.0)
        # D * gate indicator, subtracted
        unit(C * g, D + C * (gb - 1), -1.0)

    W1 = np.array(rows)
    B1 = np.array(b1)
    W2 = np.zeros((2, len(w2)))
    W2[pos] = np.array(w2)
    W0 = np.zeros((2, nf))
    W0[pos] = w0
    b = np.zeros(2)
    b[pos] = b0
    return {"W0": W0, "b": b, "W1": W1, "b1": B1, "W2": W2}
