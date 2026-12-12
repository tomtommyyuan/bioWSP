import numpy as np

# ---------------------------------------------------------------------------
# Hand-set model of the N2 collision cross section of tryptic peptide ions.
#
# CCS_z(M) = f2(M) * r_z(M) + composition terms
#   f2(M)  : compact doubly charged ions, power law in neutral mass M with an
#            effective exponent < 2/3 (the size of the N2 probe adds a constant
#            to the ion radius, so CCS grows slower than M^(2/3)).
#   r_z(M) : higher charge states unfold (Coulomb repulsion) -> extension
#            factor that grows with mass; ~1 for small, compact ions.
#   composition: at fixed mass, aliphatic side chains (L, I, V) are bulky /
#            low-density and raise the CCS, polar and charged residues
#            (D, E, N, Q, S, R, H) are dense and lower it (intrinsic size
#            parameters of residues, Valentine & Clemmer).
# The mass dependence of each charge state is put into the network as a
# piecewise-linear function of mass using ReLU hinges gated by the charge
# indicator: relu(mass + BIG*charge_is_z - BIG - knot).
# ---------------------------------------------------------------------------

M_REF = 1300.0      # Da
CCS2_REF = 400.0    # A^2, 2+ ion of neutral mass 1300 Da (m/z ~651)
P2 = 0.51         # effective exponent of the 2+ curve

# extension factors r_z(M) = a + b * (M - 1000) / 1000
R3 = (1.00, 0.030)
R4 = (1.02, 0.030)

# global per-charge scale (for calibration)
SCALE = {2: 0.94, 3: 1.05, 4: 1.08}

# per-residue CCS increment at fixed mass, A^2 (before centring)
RES_DELTA = {
    'L': 3.0, 'I': 2.5, 'V': 2.0, 'F': 1.0, 'M': 1.0, 'A': 0.5, 'C': 0.0,
    'P': 1.0, 'W': -1.0, 'Y': -1.0, 'G': -0.5, 'T': -0.5, 'S': -1.0,
    'N': -1.5, 'Q': -1.0, 'D': -2.0, 'E': -1.5, 'H': -1.5, 'K': -0.5,
    'R': -1.5,
}
RES_GAIN = 1.0
# approximate residue frequencies of human proteins (%), for centring
FREQ = {
    'L': 10.0, 'S': 8.3, 'E': 7.1, 'A': 7.0, 'G': 6.6, 'V': 6.0, 'P': 6.3,
    'K': 5.7, 'R': 5.6, 'T': 5.3, 'D': 4.7, 'I': 4.3, 'Q': 4.7, 'N': 3.6,
    'F': 3.6, 'Y': 2.7, 'H': 2.6, 'M': 2.1, 'C': 2.3, 'W': 1.2,
}

KNOTS = [600, 900, 1200, 1500, 1800, 2200, 2600, 3000, 3500, 4000, 4600,
         5300, 6000, 7000]
BIG = 20000.0


def f2(m):
    return CCS2_REF * (m / M_REF) ** P2


def curve(z, m):
    if z == 2:
        r = 1.0
    else:
        a, b = R3 if z == 3 else R4
        r = a + b * (m - 1000.0) / 1000.0
    return SCALE[z] * f2(m) * r


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    W0 = np.zeros((1, nf))
    b = np.zeros(1)

    # composition terms (centred so that an average residue adds 0)
    tot = sum(FREQ.values())
    mean_delta = sum(RES_DELTA[a] * FREQ[a] for a in FREQ) / tot
    for a, d in RES_DELTA.items():
        W0[0, idx['n_' + a]] += RES_GAIN * (d - mean_delta)

    rows_W1, rows_b1, w2 = [], [], []
    for z in (2, 3, 4):
        cz = idx['charge_is_%d' % z]
        vals = [curve(z, k) for k in KNOTS]
        # value at first knot as charge-specific intercept
        W0[0, cz] += vals[0]
        slopes = [(vals[j + 1] - vals[j]) / (KNOTS[j + 1] - KNOTS[j])
                  for j in range(len(KNOTS) - 1)]
        prev = 0.0
        for j, s in enumerate(slopes):
            row = np.zeros(nf)
            row[idx['mass']] = 1.0
            row[cz] = BIG
            rows_W1.append(row)
            rows_b1.append(-BIG - KNOTS[j])
            w2.append(s - prev)
            prev = s

    W1 = np.array(rows_W1)
    b1 = np.array(rows_b1)
    W2 = np.array(w2)[None, :]
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
