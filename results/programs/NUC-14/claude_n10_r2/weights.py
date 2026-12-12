import numpy as np

# JASPAR MA0139.1 (CTCF core, 19 positions) count matrix, from memory.
# Consensus (this orientation): T G G C C A C C A G G G G G C G C T A
_PFM = {
    'A': [87, 167, 281, 56, 8, 744, 40, 107, 851, 5, 333, 54, 12, 56, 104, 372, 82, 117, 402],
    'C': [291, 145, 49, 800, 903, 13, 528, 433, 11, 0, 3, 12, 0, 8, 733, 13, 482, 322, 181],
    'G': [76, 414, 449, 21, 0, 65, 334, 48, 32, 903, 566, 504, 890, 775, 5, 507, 307, 73, 266],
    'T': [459, 187, 134, 36, 2, 91, 11, 324, 18, 3, 9, 341, 8, 71, 67, 17, 37, 396, 59],
}
_BG = {'A': 0.295, 'C': 0.205, 'G': 0.205, 'T': 0.295}
_COMP = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}

# Configuration (kept as module constants so test scripts can vary them).
ORIENTS = ('fwd',)      # which orientations of the JASPAR matrix to try
STARTS = (-11, -10, -9)         # offset of the first matrix column
THRESH = 6.0                    # bits; a unit fires only above this PWM score
DNASE_SCALE = 1.0
DIST_SAT = None
W_MOTIF = 0.4              # logit per bit of motif score above THRESH
DNASE = {
    'dnase_motif': 0.5,
    'dnase_100bp': 1.5,
    'dnase_1kb': -1.5,
    'dnase_peak': 1.5,
    'dnase_peak_distance': -0.6,
}


def pwm_bits(orient):
    """Log2-odds matrix as list of dicts, in the requested orientation."""
    L = len(_PFM['A'])
    cols = []
    for j in range(L):
        tot = sum(_PFM[b][j] for b in 'ACGT')
        cols.append({b: np.log2(((_PFM[b][j] + 1.0) / (tot + 4.0)) / _BG[b]) for b in 'ACGT'})
    if orient == 'rev':
        cols = [{b: c[_COMP[b]] for b in 'ACGT'} for c in cols[::-1]]
    return cols


def motif_unit(features, orient, start):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    cols = pwm_bits(orient)
    for j, c in enumerate(cols):
        k = start + j
        if k < -50 or k > 50:
            continue
        for b in 'ACGT':
            w[idx['pos_%d_%s' % (k, b)]] = c[b]
    return w


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    pos = ci['occupied']

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, v in DNASE.items():
        W0[pos, idx[f]] = v * DNASE_SCALE

    units = []
    for o in ORIENTS:
        for s in STARTS:
            units.append(motif_unit(features, o, s))
    H = len(units)
    b1 = [-THRESH] * H
    w2 = [W_MOTIF] * H
    if DIST_SAT is not None:
        # cancel the distance penalty beyond DIST_SAT (log10 bp): far is far
        u = np.zeros(n)
        u[idx['dnase_peak_distance']] = 1.0
        units.append(u)
        b1.append(-DIST_SAT)
        w2.append(-DNASE['dnase_peak_distance'] * DNASE_SCALE)
    W1 = np.array(units)
    b1 = np.array(b1)
    W2 = np.zeros((2, len(units)))
    W2[pos, :] = w2
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
