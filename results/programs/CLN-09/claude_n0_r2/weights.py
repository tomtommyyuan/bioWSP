"""Hand-set model of pCR after neoadjuvant therapy in I-SPY2 (RPPA + receptor status + arm).

Everything is put in logits[1] (pCR); logits[0] stays 0, so score = logits[1].

Structure
  1. Baseline log-odds for each (arm, receptor subtype) cell, from the published I-SPY2 pCR rates,
     realised exactly by hidden units relu(arm + a*HR + b*HER2 + c) that are 1 in one cell only.
  2. Protein signatures (weighted means of median-centred endpoints, so an imputed value adds 0),
     clipped to +-cap with ReLU pairs because the endpoints have long upper tails:
       proliferation (+, all), immune (+, all, and more in the pembrolizumab arm),
       ER signalling (-, HR+ only), HER2/EGFR activation (+, HER2+ only, concave; extra for the
       HER2-targeted arms neratinib, pertuzumab, T-DM1/P), DNA-damage-response (+, VC arm),
       AKT/mTOR activation (+, MK-2206 arm).
  3. A few small linear terms (androgen receptor -, cyclin D1 -, p53 +).
"""
import numpy as np

# medians (50th percentile) of the endpoints used, from TASK.md
MED = {
    'Ki67.total': -0.36, 'Cyclin.B1.total': -0.30, 'Cyclin.A2.total': -0.19,
    'Histone.H3.S10': -0.13, 'Aurora.A.T288.B.T232.C.T198': -0.23, 'PLK1.T210': -0.06,
    'RB.S780': -0.17,
    'Estrogen.Rec.alpha.total': -0.16, 'Estrogen.Rec.alpha.S118': -0.11,
    'Androgen.Rec.total': -0.33,
    'CD3.epsilon': -0.27, 'CD3.zeta': -0.27, 'PD1..Nivolumab.': -0.04, 'PD1..Pembrolizumab.': -0.26,
    'PDL1..22C3.': -0.25, 'PDL1..28.8.': -0.19, 'PDL1..Atezolizumab.': -0.20, 'PDL1..E1L3N.': -0.26,
    'PDL1..SP142.': -0.25, 'HLA.DR.DP.DQ.DX.total': -0.37, 'HLA.DR.total': -0.22,
    'STAT1.Y701': -0.17, 'ZAP70.Y319.SYK.Y352': -0.12,
    'ERBB2.total': -0.43, 'ERBB2.Y1248': -0.30, 'EGFR.Y1068': -0.31, 'EGFR.Y1173': -0.31,
    'ERBB3.Y1289': -0.30, 'SHC.Y317': -0.30,
    'PARP.total': 0.06, 'CHK1.S345': -0.22, 'CHK2.S33.S35': -0.24, 'ATR.S428': -0.09,
    'ATM.S1981': -0.16, 'PARP..cleaved.D214': -0.22,
    'AKT.S473': -0.39, 'AKT.T308': -0.35, 'mTOR.S2448': -0.15, 'p70S6K.T389': -0.24,
    'S6RP.S240.S244': -0.30, 'PTEN.total': 0.04,
    'Cyclin.D1.total': -0.26, 'p53.total': -0.46,
}

PROLIF = {'Ki67.total': 0.25, 'Cyclin.B1.total': 0.20, 'Cyclin.A2.total': 0.15,
          'Histone.H3.S10': 0.10, 'Aurora.A.T288.B.T232.C.T198': 0.15, 'PLK1.T210': 0.05,
          'RB.S780': 0.10}
ER = {'Estrogen.Rec.alpha.total': 0.7, 'Estrogen.Rec.alpha.S118': 0.3}
IMMUNE = {'CD3.epsilon': 0.10, 'CD3.zeta': 0.10, 'PD1..Nivolumab.': 0.05, 'PD1..Pembrolizumab.': 0.05,
          'PDL1..22C3.': 0.05, 'PDL1..28.8.': 0.05, 'PDL1..Atezolizumab.': 0.05,
          'PDL1..E1L3N.': 0.05, 'PDL1..SP142.': 0.05, 'HLA.DR.DP.DQ.DX.total': 0.10,
          'HLA.DR.total': 0.10, 'STAT1.Y701': 0.15, 'ZAP70.Y319.SYK.Y352': 0.05}
HER2ACT = {'ERBB2.total': 0.30, 'ERBB2.Y1248': 0.30, 'EGFR.Y1068': 0.15, 'EGFR.Y1173': 0.10,
           'ERBB3.Y1289': 0.05, 'SHC.Y317': 0.10}
DDR = {'PARP.total': 0.25, 'CHK1.S345': 0.20, 'CHK2.S33.S35': 0.20, 'ATR.S428': 0.15,
       'ATM.S1981': 0.10, 'PARP..cleaved.D214': 0.10}
AKT = {'AKT.S473': 0.30, 'AKT.T308': 0.20, 'mTOR.S2448': 0.15, 'p70S6K.T389': 0.15,
       'S6RP.S240.S244': 0.10, 'PTEN.total': -0.10}
LINEAR = {'Androgen.Rec.total': -0.10, 'Cyclin.D1.total': -0.10, 'p53.total': 0.05}

# baseline pCR log-odds per (arm, subtype); subtypes: HRpos/HER2neg, TN, HRpos/HER2pos, HRneg/HER2pos
def _lo(p):
    return float(np.log(p / (1 - p)))

BASE = {
    'arm_Control':    {'HR+HER2-': 0.14, 'TN': 0.26, 'HR+HER2+': 0.17, 'HR-HER2+': 0.30},
    'arm_VC':         {'HR+HER2-': 0.14, 'TN': 0.51},
    'arm_AMG-386':    {'HR+HER2-': 0.20, 'TN': 0.40, 'HR+HER2+': 0.35, 'HR-HER2+': 0.50},
    'arm_MK-2206':    {'HR+HER2-': 0.17, 'TN': 0.40, 'HR+HER2+': 0.30, 'HR-HER2+': 0.48},
    'arm_N':          {'HR+HER2-': 0.12, 'TN': 0.26, 'HR+HER2+': 0.30, 'HR-HER2+': 0.56},
    'arm_Pembro':     {'HR+HER2-': 0.30, 'TN': 0.60},
    'arm_Pertuzumab': {'HR+HER2+': 0.40, 'HR-HER2+': 0.65},
    'arm_TDM1/P':     {'HR+HER2+': 0.45, 'HR-HER2+': 0.63},
}
# (coef on HR, coef on HER2, bias) so that relu(arm + .) is 1 only in that cell
CELL = {'TN': (-1, -1, 0), 'HR+HER2-': (1, -1, -1), 'HR-HER2+': (-1, 1, -1), 'HR+HER2+': (1, 1, -2)}

K = 40.0  # gate offset; |composite| stays far below this


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index('pCR')

    W0 = np.zeros((2, n)); b = np.zeros(2)
    W1 = []; b1 = []; W2 = []

    def unit(w, bias, out):
        W1.append(w); b1.append(bias); W2.append(out)

    # 1. baseline cells
    for arm, cells in BASE.items():
        for cell, p in cells.items():
            a_hr, a_her2, c = CELL[cell]
            w = np.zeros(n)
            w[idx[arm]] = 1.0; w[idx['HR']] = a_hr; w[idx['HER2']] = a_her2
            unit(w, float(c), _lo(p))

    def comp(d):
        w = np.zeros(n); c = 0.0
        for f, v in d.items():
            w[idx[f]] += v; c -= v * MED[f]
        return w, c

    def gate(names, always=False):
        """returns (w, c) with value 1 when gate open, <= 0 when closed"""
        w = np.zeros(n)
        if always:
            return w, 1.0
        for f in names:
            w[idx[f]] = 1.0
        return w, 0.0

    def piecewise(d, g, pieces):
        """add sum_k coef_k * relu(s_k*(z - t_k) + K*(g-1))"""
        zw, zc = comp(d); gw, gc = g
        for s, t, coef in pieces:
            w = s * zw + K * gw
            bias = s * (zc - t) + K * (gc - 1.0)
            unit(w, bias, coef)

    def clipped(weight, cap):
        return [(1, 0.0, weight), (1, cap, -weight), (-1, 0.0, -weight), (-1, -cap, weight)]

    def clipped_linear(d, weight, cap):
        """weight*clip(z, -cap, cap) for an always-on signature: linear part in W0, 2 units"""
        zw, zc = comp(d)
        W0[pos] += weight * zw; b[pos] += weight * zc
        unit(zw.copy(), zc - cap, -weight)
        unit(-zw, -zc - cap, weight)

    # 2. signatures
    clipped_linear(PROLIF, 0.35, 2.5)
    clipped_linear(IMMUNE, 0.30, 2.5)
    piecewise(ER, gate(['HR']), clipped(-0.35, 2.5))
    # HER2 activation among HER2+ tumours: concave increasing
    piecewise(HER2ACT, gate(['HER2']),
              [(1, 0.0, 0.35), (1, 1.5, -0.10), (1, 3.0, -0.10), (1, 6.0, -0.10), (-1, 0.0, -0.35)])
    # extra for HER2-targeted experimental arms (neratinib; pertuzumab/T-DM1+P, mutually exclusive)
    piecewise(HER2ACT, gate(['arm_N']), [(1, 0.0, 0.15), (1, 4.0, -0.15), (-1, 0.0, -0.15), (-1, -2.0, 0.15)])
    piecewise(HER2ACT, gate(['arm_Pertuzumab', 'arm_TDM1/P']),
              [(1, 0.0, 0.20), (1, 4.0, -0.20), (-1, 0.0, -0.20), (-1, -2.0, 0.20)])
    piecewise(IMMUNE, gate(['arm_Pembro']), clipped(0.40, 2.5))
    piecewise(DDR, gate(['arm_VC']), clipped(0.20, 2.5))
    piecewise(AKT, gate(['arm_MK-2206']), clipped(0.20, 2.5))

    # 3. small linear terms
    for f, v in LINEAR.items():
        W0[pos, idx[f]] += v; b[pos] -= v * MED[f]

    W1 = np.array(W1); b1 = np.array(b1)
    W2m = np.zeros((2, len(W2))); W2m[pos] = W2
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2m}
