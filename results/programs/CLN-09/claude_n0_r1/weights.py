import numpy as np

# Hand-set prior model of pCR in I-SPY2 (no fitting). See FINAL.md.

M = 30.0  # gate offset: larger than any |composite| can reach

# Prior pCR probability for each (arm, HR, HER2) cell, from the published I-SPY2 arm results.
CELL_P = {
    # arm:            HR+HER2-  HR-HER2-  HR+HER2+  HR-HER2+
    "arm_Control":    (0.13,    0.24,     0.25,     0.35),
    "arm_VC":         (0.18,    0.51,     None,     None),
    "arm_AMG-386":    (0.18,    0.33,     0.33,     0.50),
    "arm_MK-2206":    (0.17,    0.40,     0.33,     0.48),
    "arm_N":          (0.12,    0.25,     0.30,     0.56),
    "arm_Pembro":     (0.30,    0.60,     None,     None),
    "arm_Pertuzumab": (None,    None,     0.45,     0.68),
    "arm_TDM1/P":     (None,    None,     0.45,     0.64),
}

PROLIF = {"Ki67.total": 1.0, "Cyclin.B1.total": 1.0, "Cyclin.A2.total": 0.7, "PLK1.T210": 0.7,
          "Aurora.A.T288.B.T232.C.T198": 0.7, "Histone.H3.S10": 0.7, "Survivin.total": 0.5}
HORMONE = {"Estrogen.Rec.alpha.total": 1.0, "Estrogen.Rec.alpha.S118": 0.6,
           "Androgen.Rec.total": 0.6, "Androgen.Rec.S650": 0.4}
IMMUNE = {"CD3.epsilon": 1.0, "CD3.zeta": 1.0, "PD1..Nivolumab.": 0.7, "PD1..Pembrolizumab.": 0.7,
          "PDL1..22C3.": 0.4, "PDL1..28.8.": 0.4, "PDL1..Atezolizumab.": 0.4, "PDL1..E1L3N.": 0.4,
          "PDL1..SP142.": 0.4, "HLA.DR.total": 0.6, "HLA.DR.DP.DQ.DX.total": 0.6,
          "ZAP70.Y319.SYK.Y352": 0.6, "STAT1.Y701": 0.8}
APOPT = {"Caspase.3..cleaved.D175": 1.0, "Caspase.7..cleaved.D198": 1.0, "PARP..cleaved.D214": 1.0}
HER_ACT = {"ERBB2.total": 1.0, "ERBB2.Y1248": 1.0, "EGFR.Y1173": 0.6, "EGFR.Y1068": 0.4,
           "ERBB3.Y1289": 0.3, "SHC.Y317": 0.3, "ERBB2.Y877": 0.3}
HER_PHOS = {"ERBB2.Y1248": 1.0, "EGFR.Y1173": 0.8, "EGFR.Y1068": 0.6, "ERBB3.Y1289": 0.4,
            "EGFR.Y992": 0.3, "SHC.Y317": 0.3}
AKT = {"AKT.S473": 1.0, "AKT.T308": 1.0, "mTOR.S2448": 0.5, "p70S6K.T389": 0.5,
       "S6RP.S240.S244": 0.4, "GSK3aB.S21.S9": 0.3, "FOXO1.T24.FOXO3a.T32": 0.3, "PTEN.total": -0.5}
DDR = {"PARP.total": 1.0, "CHK1.S345": 0.4, "ATR.S428": 0.3, "ATM.S1981": 0.3}
ANGIO = {"TIE2.Y992": 0.5, "TIE2.S1119": 0.5, "TIE2.total": 0.5, "VEGFR2.Y996": 0.3}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    pos = classes.index("pCR")

    W0row = np.zeros(F)
    b0 = 0.0
    W1, b1, W2row = [], [], []

    def unit(w, bias, out):
        W1.append(w)
        b1.append(bias)
        W2row.append(out)

    def comp(d, center=0.0):
        """Weighted average of endpoints (weights normalised by sum |w|), minus a centre."""
        v = np.zeros(F)
        tot = sum(abs(w) for w in d.values())
        for name, w in d.items():
            v[idx[name]] += w / tot
        return v, -center

    def clipped(d, weight, c, gate=None, center=0.0):
        """Adds weight * clip(z, -c, c), active only where feature `gate` is 1 (or always)."""
        nonlocal b0
        z, zb = comp(d, center)
        g = np.zeros(F)
        gb = 0.0
        if gate is not None:
            g[idx[gate]] = M
            gb = -M
        unit(z + g, zb + c + gb, weight)
        unit(z + g, zb - c + gb, -weight)
        # the two units give weight*(clip + c) when active: remove the +c shift
        if gate is None:
            b0 -= weight * c
        else:
            W0row[idx[gate]] -= weight * c

    # 1) base rate of each arm x receptor-subtype cell
    for arm, ps in CELL_P.items():
        for (hr, her2), p in zip([(1, 0), (0, 0), (1, 1), (0, 1)], ps):
            if p is None:
                continue
            w = np.zeros(F)
            w[idx[arm]] = 1.0
            w[idx["HR"]] = 1.0 if hr else -1.0
            w[idx["HER2"]] = 1.0 if her2 else -1.0
            bias = -2.0 + (1 - hr) + (1 - her2)
            unit(w, bias, float(np.log(p / (1 - p))))

    # 2) protein effects common to all regimens
    clipped(PROLIF, 0.5, 2.5)
    clipped(HORMONE, -0.5, 2.5)
    clipped(IMMUNE, 0.4, 2.5)
    clipped(APOPT, 0.15, 2.5)

    # 3) HER2-pathway activation in HER2-positive tumours (all receive HER2-targeted drugs)
    clipped(HER_ACT, 0.5, 2.0, gate="HER2", center=1.2)

    # 4) regimen-specific effects
    clipped(HER_ACT, 0.5, 2.0, gate="arm_TDM1/P", center=1.2)
    clipped(HER_ACT, 0.25, 2.0, gate="arm_Pertuzumab", center=1.2)
    clipped(HER_PHOS, 0.35, 3.0, gate="arm_N")
    clipped(IMMUNE, 0.8, 2.5, gate="arm_Pembro")
    clipped(AKT, 0.35, 2.5, gate="arm_MK-2206")
    clipped(DDR, 0.35, 2.5, gate="arm_VC")
    clipped(ANGIO, 0.15, 2.5, gate="arm_AMG-386")

    H = len(W1)
    W0 = np.zeros((2, F))
    W0[pos] = W0row
    b = np.zeros(2)
    b[pos] = b0
    W2 = np.zeros((2, H))
    W2[pos] = np.array(W2row)
    return {"W0": W0, "b": b, "W1": np.array(W1), "b1": np.array(b1), "W2": W2}
