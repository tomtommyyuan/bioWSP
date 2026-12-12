"""Hand-written signal-peptide detector (no training).

A classical Sec/SPI signal peptide has three parts:
  n-region  (1-5 res, often K/R, few D/E)
  h-region  (7-15 res, a continuous stretch of L/A/V/I/F/M/C, no charges)
  c-region  (3-7 res, more polar, ending in the "AxA" rule: small residues at -3 and -1,
             no proline at +1), followed by cleavage 14-46 res after Met1.
The filters below encode those rules directly.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}


def vec(d, default=0.0):
    v = np.full(20, float(default))
    for a, x in d.items():
        v[IDX[a]] = x
    return v


# h-region preference (signal-peptide flavoured hydrophobicity; L dominant, charges strongly penalised)
HYD = vec({
    'L': 1.0, 'I': 0.8, 'V': 0.7, 'F': 0.8, 'M': 0.6, 'A': 0.55, 'C': 0.6, 'W': 0.6,
    'G': 0.0, 'T': 0.0, 'S': 0.0, 'Y': 0.0,
    'P': -0.5, 'H': -0.5, 'N': -0.8, 'Q': -0.7,
    'D': -1.6, 'E': -1.6, 'K': -1.3, 'R': -1.3,
})

# cleavage-site position preferences (von Heijne)
M3 = vec({'A': 1.0, 'V': 0.7, 'S': 0.5, 'T': 0.5, 'C': 0.5, 'G': 0.4, 'I': 0.3, 'L': 0.2,
          'P': -1.0, 'D': -1.0, 'E': -1.0, 'K': -1.0, 'R': -1.0, 'F': -0.6, 'W': -0.6, 'Y': -0.6,
          'H': -0.4, 'N': -0.4, 'Q': -0.3, 'M': -0.2})
M2 = vec({'P': -0.6, 'D': -0.2, 'E': -0.1, 'L': 0.2, 'S': 0.2, 'Q': 0.2, 'H': 0.2, 'W': 0.2,
          'F': 0.1, 'Y': 0.1, 'R': 0.1, 'G': 0.0})
M1 = vec({'A': 1.5, 'G': 1.0, 'S': 0.9, 'C': 0.9, 'T': 0.3, 'Q': 0.0,
          'P': -1.5, 'D': -1.2, 'E': -1.2, 'K': -1.2, 'R': -1.2, 'F': -1.2, 'W': -1.2, 'Y': -1.2,
          'L': -1.0, 'I': -1.2, 'V': -1.0, 'M': -1.0, 'H': -0.8, 'N': -0.6}, default=-1.0)
P1 = vec({'P': -1.2, 'C': -0.2})
# c-region (-5,-4): polar/helix-breaking residues welcome, charges not
CREG = vec({'G': 0.3, 'P': 0.4, 'S': 0.3, 'T': 0.2, 'A': 0.2, 'Q': 0.1, 'N': 0.1, 'H': 0.1,
            'D': -0.4, 'E': -0.4, 'K': -0.3, 'R': -0.3})


def hyd_filter(w, start, end, bias, pool='max'):
    return dict(weight=np.tile(HYD, (w, 1)), bias=float(bias), pool=pool, start=start, end=end)


def build(features, classes):
    filters, v = [], []

    # 1-3: hydrophobic h-region cores of several lengths, early in the sequence
    filters.append(hyd_filter(8, 1, 28, -1.0)); v.append(0.5)
    filters.append(hyd_filter(11, 1, 26, -1.0)); v.append(0.4)
    filters.append(hyd_filter(15, 0, 24, -1.0)); v.append(0.25)

    # 4: full signal-peptide template: 10 h + 3 late-h + 2 c + (-3,-2,-1) + (+1)
    W = np.zeros((19, 20))
    W[0:10] = 0.5 * HYD
    W[10:13] = 0.3 * HYD
    W[13:15] = CREG
    W[15] = M3
    W[16] = M2
    W[17] = M1
    W[18] = P1
    # cleavage (-1 = offset 17) between residue 13 and 45 -> t in [0, 28]
    filters.append(dict(weight=W, bias=-1.0, pool='max', start=0, end=29)); v.append(0.8)

    # 5: acidic residues in n/h-region (positions 1-24) are rare in signal peptides
    filters.append(dict(weight=vec({'D': 1.0, 'E': 1.0})[None, :], bias=0.0, pool='mean',
                        start=1, end=25)); v.append(-6.0)

    # 6: positive n-region (K/R in positions 1-5)
    filters.append(dict(weight=vec({'K': 1.0, 'R': 1.0})[None, :], bias=0.0, pool='max',
                        start=1, end=6)); v.append(0.4)

    # 7: very long continuous hydrophobic stretch = transmembrane / signal anchor, not an SP
    filters.append(hyd_filter(20, 0, 40, -8.5)); v.append(-1.2)

    # 8: h-region starting early (n-region of SPs is short; signal anchors have longer N-tails)
    filters.append(hyd_filter(10, 1, 13, -1.0)); v.append(0.6)

    V = np.zeros((2, len(filters)))
    V[1] = np.array(v)
    b = np.array([0.0, -6.0])
    return dict(filters=filters, V=V, b=b)
