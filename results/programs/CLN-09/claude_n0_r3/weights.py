"""Hand-set model of pCR after neoadjuvant treatment in I-SPY2 (RPPA + receptor status + arm).

score = logits[1] - logits[0]; logits[0] is kept at 0, so the score is a pCR log-odds built from
  1. a lookup table of prior log-odds for every (arm, HR, HER2) combination (exact indicator units),
  2. clipped, gated protein composites (each composite costs two ReLU units: clip(z, -L, U)).
No number here was fitted to data.
"""
import numpy as np

M = 200.0  # gate strength; far larger than any |z| a composite can reach


def _logit(p):
    return float(np.log(p / (1.0 - p)))


# Prior pCR probability of each subtype in each arm (from the published I-SPY2 arm results).
#            (HR+HER2-, HR-HER2-, HR+HER2+, HR-HER2+)
PRIOR = {
    "arm_Control":    (0.13, 0.24, 0.18, 0.33),
    "arm_VC":         (0.15, 0.51, None, None),
    "arm_AMG-386":    (0.19, 0.40, 0.30, 0.50),
    "arm_MK-2206":    (0.17, 0.40, 0.30, 0.48),
    "arm_N":          (0.12, 0.25, 0.30, 0.56),
    "arm_Pembro":     (0.30, 0.60, None, None),
    "arm_Pertuzumab": (None, None, 0.40, 0.65),
    "arm_TDM1/P":     (None, None, 0.45, 0.62),
}
SUBTYPES = [(1, 0), (0, 0), (1, 1), (0, 1)]  # (HR, HER2) in the order of PRIOR tuples

# Proliferation (all patients): higher proliferation -> chemosensitive -> more pCR.
PROLIF = {"Ki67.total": 0.30, "Cyclin.B1.total": 0.20, "PLK1.T210": 0.12,
          "Histone.H3.S10": 0.10, "Aurora.A.T288.B.T232.C.T198": 0.12,
          "Cyclin.A2.total": 0.10, "RB.S780": 0.05}

# Luminal/hormone programme within HR+ tumours: strong ER/AR signalling -> chemoresistant.
LUMINAL = {"Estrogen.Rec.alpha.total": -0.35, "Estrogen.Rec.alpha.S118": -0.10,
           "Androgen.Rec.total": -0.12, "Androgen.Rec.S650": -0.05,
           "Cyclin.D1.total": -0.08, "E.cadherin.total": 0.06}
LUMINAL_CENTER = {"Estrogen.Rec.alpha.total": 0.6, "Estrogen.Rec.alpha.S118": 0.3}

# Immune infiltrate (all patients; mostly array 3 markers, constant where not measured).
IMMUNE = {"STAT1.Y701": 0.12, "CD3.epsilon": 0.10, "CD3.zeta": 0.10,
          "PD1..Nivolumab.": 0.05, "PD1..Pembrolizumab.": 0.05,
          "PDL1..22C3.": 0.04, "PDL1..28.8.": 0.04, "PDL1..Atezolizumab.": 0.04,
          "PDL1..E1L3N.": 0.04, "PDL1..SP142.": 0.04,
          "HLA.DR.total": 0.10, "HLA.DR.DP.DQ.DX.total": 0.08, "ZAP70.Y319.SYK.Y352": 0.05}

# Extra immune weight in the pembrolizumab arm (PD-1 blockade needs a pre-existing T-cell response).
PEMBRO = {"STAT1.Y701": 0.18, "CD3.epsilon": 0.15, "CD3.zeta": 0.15,
          "PD1..Nivolumab.": 0.10, "PD1..Pembrolizumab.": 0.10,
          "PDL1..22C3.": 0.07, "PDL1..28.8.": 0.07, "PDL1..Atezolizumab.": 0.07,
          "PDL1..E1L3N.": 0.07, "PDL1..SP142.": 0.07,
          "HLA.DR.total": 0.15, "HLA.DR.DP.DQ.DX.total": 0.10, "ZAP70.Y319.SYK.Y352": 0.08,
          "JAK1.Y1022.Y1023": 0.04}

# HER2 dependence within HER2+ tumours: high/active HER2 -> response to HER2-directed therapy;
# PI3K/AKT activation -> resistance to trastuzumab.
HER2DEP = {"ERBB2.total": 0.40, "ERBB2.Y1248": 0.28, "ERBB2.Y877": 0.05,
           "EGFR.Y1173": 0.06, "AKT.S473": -0.08, "PTEN.total": 0.05}
HER2_CENTER = {"ERBB2.total": 1.4, "ERBB2.Y1248": 1.0, "ERBB2.Y877": 0.5}

# T-DM1 + pertuzumab: HER2/EGFR co-activation predicts response.
TDM1 = {"ERBB2.Y1248": 0.22, "EGFR.Y1173": 0.15, "EGFR.Y1068": 0.06, "ERBB2.total": 0.08}
TDM1_CENTER = {"ERBB2.Y1248": 1.0, "EGFR.Y1173": 0.3, "EGFR.Y1068": 0.3, "ERBB2.total": 1.4}

# Neratinib (pan-HER TKI): HER-family phosphorylation.
NERAT = {"ERBB2.Y1248": 0.14, "EGFR.Y1173": 0.10, "EGFR.Y1068": 0.08, "ERBB3.Y1289": 0.05}

# Pertuzumab (dimerisation blocker): ligand-driven HER2/HER3 signalling.
PERT = {"ERBB3.Y1289": 0.08, "ERBB2.Y1248": 0.08, "Heregulin.total": 0.04}
PERT_CENTER = {"ERBB2.Y1248": 1.0, "ERBB3.Y1289": 0.5}

# MK-2206 (AKT inhibitor): AKT/mTOR pathway activation.
MK = {"AKT.S473": 0.10, "AKT.T308": 0.10, "mTOR.S2448": 0.06, "p70S6K.T389": 0.05}

# Veliparib + carboplatin: proliferation and PARP/DNA damage response.
VC = {"Ki67.total": 0.12, "Cyclin.B1.total": 0.08, "PARP.total": 0.10, "CHK1.S345": 0.04}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    rows_W1, rows_b1, w2 = [], [], []
    W0 = np.zeros((2, n))
    b = np.zeros(2)

    # ---- 1. exact (arm, HR, HER2) indicator units ----
    for arm, probs in PRIOR.items():
        for (hr, her2), p in zip(SUBTYPES, probs):
            if p is None:
                continue
            w = np.zeros(n)
            w[idx[arm]] = 1.0
            bias = -2.0
            w[idx["HR"]] = 1.0 if hr else -1.0
            bias += 0.0 if hr else 1.0
            w[idx["HER2"]] = 1.0 if her2 else -1.0
            bias += 0.0 if her2 else 1.0
            rows_W1.append(w); rows_b1.append(bias); w2.append(_logit(p))

    # ---- 2. clipped composites, optionally gated by one binary feature ----
    def composite(weights, lo, hi, gate=None, center=None):
        center = center or {}
        w = np.zeros(n)
        c = 0.0
        for f, v in weights.items():
            w[idx[f]] += v
            c -= v * center.get(f, 0.0)
        g = 0.0
        if gate is not None:
            w[idx[gate]] += M
            g = M
        # unit a = relu(z + lo - M(1-g)), unit b = relu(z - hi - M(1-g)); a - b = clip(z,-lo,hi) + lo
        rows_W1.append(w.copy()); rows_b1.append(c + lo - g); w2.append(1.0)
        rows_W1.append(w.copy()); rows_b1.append(c - hi - g); w2.append(-1.0)
        # remove the +lo offset
        if gate is None:
            b[1] -= lo
        else:
            W0[1, idx[gate]] -= lo

    composite(PROLIF, 1.0, 1.4)
    composite(IMMUNE, 0.8, 1.0)
    composite(LUMINAL, 1.0, 0.8, gate="HR", center=LUMINAL_CENTER)
    composite(HER2DEP, 1.4, 1.0, gate="HER2", center=HER2_CENTER)
    composite(PEMBRO, 1.0, 1.4, gate="arm_Pembro")
    composite(TDM1, 0.8, 0.8, gate="arm_TDM1/P", center=TDM1_CENTER)
    composite(NERAT, 0.5, 0.8, gate="arm_N")
    composite(PERT, 0.4, 0.4, gate="arm_Pertuzumab", center=PERT_CENTER)
    composite(MK, 0.5, 0.6, gate="arm_MK-2206")
    composite(VC, 0.6, 0.7, gate="arm_VC")

    W1 = np.array(rows_W1)
    b1 = np.array(rows_b1)
    W2 = np.zeros((2, len(w2)))
    W2[1] = np.array(w2)
    assert W1.shape[0] <= 64
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
