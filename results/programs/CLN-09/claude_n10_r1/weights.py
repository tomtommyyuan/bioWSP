"""Hand-written model of pCR after neoadjuvant therapy in I-SPY2 (RPPA + receptor status + arm).

score = logit(pCR) (all weight sits on the pCR row; the no_pCR row is zero).

Parts:
  1. A prior log-odds for every (arm x receptor subtype) cell, from the published I-SPY2
     results; each cell is one hidden ReLU unit that fires only for that cell.
  2. Protein modules (means of related endpoints), each clipped to a range with two ReLU
     units so the long upper tails of the linear-scale RPPA values cannot dominate:
       proliferation (+), luminal/ER/AR (-), immune (+, stronger in the pembrolizumab arm),
       HER2-pathway activation (+, only in HER2-positive patients, who all got HER2 drugs).
"""
import numpy as np

K = 30.0  # gate strength for indicator-gated units
PROT = 1.0  # scale of all protein terms (1 = full model; 0 = arm x subtype priors only)

# Prior pCR probability for each arm and subtype (HR, HER2).
CELL_P = {
    'arm_Control':    {(0, 0): 0.23, (1, 0): 0.13, (0, 1): 0.30, (1, 1): 0.18},
    'arm_VC':         {(0, 0): 0.50, (1, 0): 0.15},
    'arm_AMG-386':    {(0, 0): 0.38, (1, 0): 0.18, (0, 1): 0.50, (1, 1): 0.33},
    'arm_MK-2206':    {(0, 0): 0.40, (1, 0): 0.15, (0, 1): 0.48, (1, 1): 0.30},
    'arm_N':          {(0, 0): 0.25, (1, 0): 0.12, (0, 1): 0.55, (1, 1): 0.30},
    'arm_Pembro':     {(0, 0): 0.60, (1, 0): 0.30},
    'arm_Pertuzumab': {(0, 1): 0.68, (1, 1): 0.42},
    'arm_TDM1/P':     {(0, 1): 0.64, (1, 1): 0.45},
}

PROLIF = {
    'Ki67.total': 1.0, 'Cyclin.B1.total': 1.0, 'PLK1.T210': 0.8, 'Histone.H3.S10': 0.8,
    'Aurora.A.T288.B.T232.C.T198': 0.8, 'Cyclin.A2.total': 0.8, 'Survivin.total': 0.4,
    'CHK1.S345': 0.3,
}
LUMINAL = {
    'Estrogen.Rec.alpha.total': 1.0, 'Estrogen.Rec.alpha.S118': 0.7, 'Androgen.Rec.total': 0.7,
    'Androgen.Rec.S650': 0.3, 'Cyclin.D1.total': 0.3, 'IGFBP5.total': 0.3, 'IGF1R.total': 0.2,
}
IMMUNE = {
    'CD3.epsilon': 1.0, 'CD3.zeta': 1.0, 'ZAP70.Y319.SYK.Y352': 0.5,
    'HLA.DR.total': 0.8, 'HLA.DR.DP.DQ.DX.total': 0.8,
    'PDL1..22C3.': 0.5, 'PDL1..28.8.': 0.5, 'PDL1..Atezolizumab.': 0.5, 'PDL1..E1L3N.': 0.5,
    'PDL1..SP142.': 0.5, 'PD1..Nivolumab.': 0.4, 'PD1..Pembrolizumab.': 0.4,
    'STAT1.Y701': 1.0,
}
HER2PATH = {
    'ERBB2.total': 1.0, 'ERBB2.Y1248': 1.0, 'ERBB2.Y877': 0.5, 'EGFR.Y1173': 0.5,
    'EGFR.Y1068': 0.4, 'ERBB3.Y1289': 0.5, 'SHC.Y317': 0.4,
}
# Typical value of the HER2 module in HER2-positive tumours (centre for the gated term).
HER2_CENTER = 1.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index('pCR')

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    rows1, b1s, w2s = [], [], []

    def unit(vec, bias, w2):
        rows1.append(vec)
        b1s.append(bias)
        w2s.append(w2)

    def vec_of(d):
        v = np.zeros(n)
        tot = sum(d.values())
        for f, w in d.items():
            v[idx[f]] += w / tot
        return v

    # 1. cell priors
    hr, her2 = idx['HR'], idx['HER2']
    for arm, cells in CELL_P.items():
        a = idx[arm]
        for (h, e), p in cells.items():
            v = np.zeros(n)
            v[a] = 1.0
            v[hr] = 1.0 if h else -1.0
            v[her2] = 1.0 if e else -1.0
            bias = -float(h + e)  # =1 only in this cell, else <=0
            unit(v, bias, float(np.log(p / (1 - p))))

    # 2. clipped protein modules: w * clip(m, lo, hi)
    def clipped(mvec, w, lo, hi, offset=0.0):
        w = w * PROT
        W0[pos] += w * mvec
        b[pos] += w * offset
        unit(mvec, offset - hi, -w)   # remove part above hi
        unit(-mvec, lo - offset, w)   # add back part below lo

    clipped(vec_of(PROLIF), 0.55, -2.0, 2.0)
    clipped(vec_of(LUMINAL), -0.45, -2.0, 2.0)
    clipped(vec_of(IMMUNE), 0.45, -2.0, 2.0)

    # immune extra effect within the pembrolizumab arm (gated, clipped at +-2)
    im = vec_of(IMMUNE)
    g = np.zeros(n)
    g[idx['arm_Pembro']] = K
    for sgn in (1.0, -1.0):
        unit(sgn * im + g, -K, sgn * 0.5 * PROT)
        unit(sgn * im + g, -K - 2.0, -sgn * 0.5 * PROT)

    # HER2 pathway activation, only in HER2-positive patients; centred, clipped at [-2, +2.5]
    hp = vec_of(HER2PATH)
    g = np.zeros(n)
    g[her2] = K
    w = 0.5 * PROT
    unit(hp + g, -K - HER2_CENTER, w)
    unit(-hp + g, -K + HER2_CENTER, -w)
    unit(hp + g, -K - HER2_CENTER - 2.5, -w)
    unit(-hp + g, -K + HER2_CENTER - 2.0, w)

    W1 = np.array(rows1)
    b1 = np.array(b1s)
    W2 = np.zeros((2, len(w2s)))
    W2[pos] = np.array(w2s)
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
