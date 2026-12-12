"""Hand-set model of pCR after neoadjuvant treatment in I-SPY2 (see FINAL.md).

score = logit(pCR) =  table[arm, HR, HER2]                      (hidden "cell" indicator units)
                    + sum of gated, clamped protein composites    (hidden unit pairs)

Nothing is fitted: the cell table holds approximate pCR rates of each arm and receptor subtype as
published for I-SPY2, and the protein composites encode known biology (proliferation, estrogen
signalling, HER2/EGFR activation, immune infiltration, ...) with hand-chosen signs and sizes.
"""
import math
import numpy as np

ARMS = ["Control", "VC", "AMG-386", "MK-2206", "N", "Pembro", "Pertuzumab", "TDM1/P"]

# Approximate pCR rates (as trial recorded them) by arm and subtype (HR, HER2); None = arm closed.
PCR = {
    "Control":    {(1, 0): 0.15, (0, 0): 0.26, (1, 1): 0.17, (0, 1): 0.33},
    "VC":         {(1, 0): 0.15, (0, 0): 0.51, (1, 1): None, (0, 1): None},
    "AMG-386":    {(1, 0): 0.20, (0, 0): 0.40, (1, 1): 0.30, (0, 1): 0.50},
    "MK-2206":    {(1, 0): 0.17, (0, 0): 0.40, (1, 1): 0.30, (0, 1): 0.48},
    "N":          {(1, 0): 0.10, (0, 0): 0.25, (1, 1): 0.30, (0, 1): 0.56},
    "Pembro":     {(1, 0): 0.30, (0, 0): 0.60, (1, 1): None, (0, 1): None},
    "Pertuzumab": {(1, 0): None, (0, 0): None, (1, 1): 0.40, (0, 1): 0.68},
    "TDM1/P":     {(1, 0): None, (0, 0): None, (1, 1): 0.45, (0, 1): 0.64},
}

PROLIF = {"Ki67.total": 1.0, "Cyclin.B1.total": 1.0, "PLK1.T210": 1.0,
          "Aurora.A.T288.B.T232.C.T198": 1.0, "Histone.H3.S10": 0.7, "Cyclin.A2.total": 1.0}
ER = {"Estrogen.Rec.alpha.total": 1.0}
HER2ACT = {"ERBB2.total": 1.0, "ERBB2.Y1248": 1.0, "ERBB2.Y877": 0.5, "EGFR.Y1173": 0.5,
           "EGFR.Y1068": 0.3, "ERBB3.Y1289": 0.3}
IMMUNE = {"CD3.epsilon": 1.0, "CD3.zeta": 1.0, "HLA.DR.total": 1.0, "HLA.DR.DP.DQ.DX.total": 1.0,
          "PD1..Nivolumab.": 0.5, "PD1..Pembrolizumab.": 0.5, "PDL1..22C3.": 0.3, "PDL1..28.8.": 0.3,
          "PDL1..Atezolizumab.": 0.3, "PDL1..E1L3N.": 0.3, "PDL1..SP142.": 0.3,
          "ZAP70.Y319.SYK.Y352": 0.5, "STAT1.Y701": 1.0}
DDR = {"PARP.total": 1.0, "CHK1.S345": 1.0, "ATR.S428": 0.5, "CHK2.S33.S35": 0.5}
AKTMTOR = {"AKT.S473": 1.0, "AKT.T308": 1.0, "mTOR.S2448": 0.5, "p70S6K.T389": 0.5, "S6RP.S240.S244": 0.5}
TIE2 = {"TIE2.Y992": 1.0, "TIE2.S1119": 1.0, "TIE2.total": 1.0, "VEGFR2.Y996": 0.5}
AR = {"Androgen.Rec.total": 1.0}

# (composite, center, lo, hi, weight, gate)   gate = (arm or None, HR or None, HER2 or None)
TERMS = [
    (PROLIF, -0.25, -1.5, 2.5, 0.45, (None, 1, None)),
    (PROLIF, 0.30, -1.5, 2.5, 0.30, (None, 0, None)),
    (ER, 0.50, -2.0, 2.5, -0.45, (None, 1, None)),
    (HER2ACT, 1.00, -1.5, 3.0, 0.40, (None, None, 1)),
    (HER2ACT, 1.00, -1.5, 3.0, 0.20, ("N", None, 1)),
    (HER2ACT, 1.00, -1.5, 3.0, 0.20, ("Pertuzumab", None, 1)),
    (HER2ACT, 1.00, -1.5, 3.0, 0.20, ("TDM1/P", None, 1)),
    (IMMUNE, 0.00, -1.5, 2.5, 0.30, (None, None, None)),
    (IMMUNE, 0.00, -1.5, 2.5, 0.40, ("Pembro", None, None)),
    (DDR, 0.00, -1.5, 2.5, 0.20, ("VC", None, None)),
    (AKTMTOR, 0.00, -1.0, 3.0, 0.10, ("MK-2206", None, None)),
    (TIE2, 0.00, -1.5, 2.5, 0.10, ("AMG-386", None, None)),
    (AR, 0.00, -1.0, 3.0, -0.30, (None, 0, None)),
]

BIG = 60.0
PROTEIN_SCALE = 1.0  # 1.0 = the hand-set sizes; dev checks: 0.0 -> 0.736, 1.0 -> 0.777, 1.5 -> 0.763
TERMS = [(c, ce, lo, hi, w * PROTEIN_SCALE, g) for (c, ce, lo, hi, w, g) in TERMS]


def _logit(p):
    return math.log(p / (1.0 - p))


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("pCR")
    i_hr, i_her2 = idx["HR"], idx["HER2"]
    arm_i = {a: idx["arm_" + a] for a in ARMS}

    W1_rows, b1_vals, w2_vals = [], [], []

    def active(gate, arm, hr, her2):
        ga, gh, ge = gate
        return (ga is None or ga == arm) and (gh is None or gh == hr) and (ge is None or ge == her2)

    def gate_lin(gate):
        """Vector v, bias c with v.x + c = 0 when gate is active, <= -1 otherwise."""
        ga, gh, ge = gate
        v = np.zeros(n)
        c = 0.0
        if ga is not None:
            v[arm_i[ga]] += 1.0
            c -= 1.0
        if gh is not None:
            if gh == 1:
                v[i_hr] += 1.0
                c -= 1.0
            else:
                v[i_hr] -= 1.0
        if ge is not None:
            if ge == 1:
                v[i_her2] += 1.0
                c -= 1.0
            else:
                v[i_her2] -= 1.0
        return v, c

    # cell offsets from clamp lower bounds: term = w*(clamp(z)-lo) when active, so add w*lo to the cell
    cell_extra = {}
    for arm in ARMS:
        for key in PCR[arm]:
            hr, her2 = key
            cell_extra[(arm, key)] = sum(w * lo for (_, _, lo, _, w, g) in TERMS if active(g, arm, hr, her2))

    # cell indicator units: relu(arm + [HR or 1-HR] + [HER2 or 1-HER2] - 2)
    for arm in ARMS:
        for (hr, her2), p in PCR[arm].items():
            if p is None:
                continue
            v = np.zeros(n)
            c = -2.0
            v[arm_i[arm]] = 1.0
            if hr == 1:
                v[i_hr] += 1.0
            else:
                v[i_hr] -= 1.0
                c += 1.0
            if her2 == 1:
                v[i_her2] += 1.0
            else:
                v[i_her2] -= 1.0
                c += 1.0
            W1_rows.append(v)
            b1_vals.append(c)
            w2_vals.append(_logit(p) + cell_extra[(arm, (hr, her2))])

    # gated clamped composite pairs
    for comp, center, lo, hi, w, gate in TERMS:
        a = np.zeros(n)
        tot = sum(comp.values())
        for f, wt in comp.items():
            a[idx[f]] += wt / tot
        gv, gc = gate_lin(gate)
        for edge, sgn in ((lo, 1.0), (hi, -1.0)):
            W1_rows.append(a + BIG * gv)
            b1_vals.append(-center - edge + BIG * gc)
            w2_vals.append(sgn * w)

    H = len(W1_rows)
    assert H <= 64, H
    W1 = np.array(W1_rows)
    b1 = np.array(b1_vals)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(w2_vals)
    W0 = np.zeros((2, n))
    b = np.zeros(2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
