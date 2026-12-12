"""Hand-written signal-peptide detector (no training).

Signal peptides (Sec/SPI) have a tripartite structure:
  n-region : 1-5 residues, often positively charged (K/R), no acidic residues
  h-region : 7-15 apolar residues, Leu-rich, no charges, few Pro
  c-region : 3-7 polar/small residues ending in the "A-X-A" cleavage motif
             (small residue at -3 and -1, no Pro at -3..+1)
and the whole thing is 14-46 residues long, so the h-region sits within the first
~35 residues. Main confounders: N-terminal transmembrane segments / signal anchors
(longer, >=18 residues, hydrophobic, no cleavage site) and mitochondrial presequences
(Arg-rich, amphipathic, not hydrophobic).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"


def vec(d, default=0.0):
    v = np.full(20, float(default))
    for k, x in d.items():
        v[AA.index(k)] = x
    return v


# h-region propensity: Leu dominant, other apolar residues good, charges very bad.
HSP = vec({
    'L': 1.0, 'A': 0.55, 'V': 0.7, 'I': 0.7, 'F': 0.75, 'M': 0.55, 'C': 0.5, 'W': 0.6,
    'G': 0.05, 'S': 0.0, 'T': 0.05, 'Y': 0.1, 'P': -0.4, 'H': -0.6, 'Q': -0.7,
    'N': -0.8, 'D': -1.6, 'E': -1.6, 'K': -1.4, 'R': -1.4,
})

# Generic hydrophobicity (Kyte-Doolittle / 4.5) for TM-segment detection.
KD = vec({
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
    'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
    'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}) / 4.5

# c-region / cleavage-site position preferences (relative to cleavage site).
M3 = vec({'A': 1.0, 'V': 0.6, 'S': 0.5, 'C': 0.5, 'T': 0.4, 'G': 0.3, 'I': 0.3,
          'L': 0.2, 'P': -1.0, 'D': -0.8, 'E': -0.8, 'K': -0.8, 'R': -0.8,
          'F': -0.3, 'W': -0.5, 'Y': -0.3, 'H': -0.3, 'N': -0.3, 'Q': -0.3, 'M': 0.0})
M1 = vec({'A': 1.2, 'G': 0.8, 'S': 0.7, 'C': 0.7, 'T': 0.3, 'Q': -0.3, 'P': -1.5,
          'D': -1.0, 'E': -1.0, 'K': -1.0, 'R': -1.0, 'L': -0.8, 'I': -1.0, 'V': -0.6,
          'F': -1.0, 'W': -1.0, 'Y': -1.0, 'M': -0.8, 'H': -0.5, 'N': -0.6})
M2 = vec({'P': -0.3, 'H': 0.2, 'Q': 0.2, 'S': 0.2, 'A': 0.2, 'R': 0.1, 'L': 0.1,
          'D': -0.3, 'E': -0.2, 'K': -0.2})
# -5, -4: polar/helix breakers welcome (G, P, S, T), the hydrophobic stretch should end
CPOL = vec({'G': 0.4, 'P': 0.4, 'S': 0.3, 'T': 0.2, 'A': 0.2, 'Q': 0.1, 'N': 0.1,
            'H': 0.1, 'R': 0.0, 'L': -0.1, 'I': -0.2, 'V': -0.2, 'F': -0.2,
            'D': -0.3, 'E': -0.3, 'K': -0.2})
# +1: Pro is forbidden, otherwise mostly anything
P1 = vec({'P': -1.0, 'A': 0.1, 'E': 0.2, 'Q': 0.2, 'D': 0.1, 'S': 0.1})


def build(features, classes):
    filters = []
    V1 = []

    # 1) h-region, width 8, must start within first ~30 residues
    w = 8
    filters.append(dict(weight=np.tile(HSP, (w, 1)), bias=-3.0, pool='max', start=1, end=22))
    V1.append(1.0)

    # 2) h-region, width 12
    w = 12
    filters.append(dict(weight=np.tile(HSP, (w, 1)), bias=-4.5, pool='max', start=1, end=20))
    V1.append(0.7)

    # 3) h-region end + cleavage site motif. Filter layout (width 17):
    #   j=0..8  : end of h-region (hydrophobic)
    #   j=9,10  : -5,-4
    #   j=11    : -3
    #   j=12    : -2
    #   j=13    : -1
    #   j=14    : +1
    #   j=15,16 : +2,+3 (mild Pro avoidance)
    W = np.zeros((17, 20))
    for j in range(9):
        W[j] = 0.45 * HSP
    W[9] = CPOL
    W[10] = CPOL
    W[11] = M3
    W[12] = M2
    W[13] = M1
    W[14] = P1
    W[15] = 0.3 * P1
    W[16] = 0.0
    # cleavage after position 13..46 -> -1 residue at index 12..45 -> t = idx-13
    filters.append(dict(weight=W, bias=-3.0, pool='max', start=0, end=33))
    V1.append(1.0)

    # 4) long TM segment (>=20 hydrophobic residues): signal anchors / TM helices
    w = 20
    filters.append(dict(weight=np.tile(KD, (w, 1)), bias=-9.0, pool='max',
                        start=0, end=70 - w + 1))
    V1.append(-2.0)

    # 5) acidic residues in the n-region (first 12): SPs avoid them
    W = np.tile(vec({'D': 1.0, 'E': 1.0}), (1, 1))
    filters.append(dict(weight=W, bias=0.0, pool='mean', start=1, end=12))
    V1.append(-8.0)

    V1 = np.array(V1)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = V1
    b = np.array([0.0, -1.0])
    return dict(filters=filters, V=V, b=b)
