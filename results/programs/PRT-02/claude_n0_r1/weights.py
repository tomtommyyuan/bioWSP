import numpy as np

# Hand-set model of the N2 collision cross section (A^2) of tryptic peptide ions (timsTOF, Meier et al. 2021).
#
# Core: one power law in neutral mass per charge state, CCS_z(M) = A_z * (M / M_z)^b_z, anchored on the
# position of the 2+, 3+ and 4+ bands of tryptic peptides in timsTOF 1/K0-vs-m/z maps
# (CCS ~= 202 A^2 * z * 1/K0 in N2), and checked against the stated training mean (473 A^2) given the
# charge fractions. The power law is represented exactly at a set of knots by charge-gated ReLU units
# (piecewise-linear interpolation), with linear extrapolation outside the knots.
#
# Correction: a small residue-composition term from intrinsic size parameters (aliphatic L/I/V make an
# ion larger than its mass suggests, acidic/polar/amide residues smaller), centred so the average tryptic
# composition gives zero net shift.

POWER = {  # charge: (anchor mass Da, CCS at anchor A^2, exponent)
    2: (1000.0, 345.0, 0.60),
    3: (2400.0, 600.0, 0.62),
    4: (3000.0, 730.0, 0.65),
}
# 2+ ions above ~2400 Da sit near the top of the timsTOF mobility window (1/K0 ~ 1.6), so only compact ones
# are seen there: flatten the 2+ curve above this mass
Z2_FLAT = (2400.0, 0.50)
KNOTS = [600.0, 1000.0, 1400.0, 1800.0, 2400.0, 3000.0, 3800.0, 5000.0, 6500.0]
BIG = 1.0e5

# intrinsic size parameters (relative to the average residue); deviation from 1 is used
SIZE = {
    'L': 1.10, 'I': 1.08, 'V': 1.05, 'F': 1.02, 'M': 1.00, 'W': 0.98, 'Y': 0.97, 'A': 1.00,
    'G': 0.95, 'P': 0.98, 'C': 0.90, 'S': 0.92, 'T': 0.95, 'N': 0.92, 'Q': 0.96, 'D': 0.88,
    'E': 0.92, 'H': 0.95, 'K': 1.02, 'R': 0.98,
}
# approximate residue frequencies in human tryptic peptides, used only to centre the correction
FREQ = {
    'L': .100, 'I': .045, 'V': .060, 'F': .040, 'M': .022, 'W': .012, 'Y': .030, 'A': .070,
    'G': .065, 'P': .060, 'C': .020, 'S': .080, 'T': .055, 'N': .040, 'Q': .045, 'D': .050,
    'E': .070, 'H': .025, 'K': .060, 'R': .055,
}
K_SIZE = 15.0  # A^2 per unit of size-parameter deviation per residue


def ccs_power(z, m):
    m0, c0, b = POWER[z]
    if z == 2 and m > Z2_FLAT[0]:
        return ccs_power(2, Z2_FLAT[0]) * (m / Z2_FLAT[0]) ** Z2_FLAT[1]
    return c0 * (m / m0) ** b


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)
    W1, b1, W2 = [], [], []

    for z in (2, 3, 4):
        cz = idx['charge_is_%d' % z]
        vals = [ccs_power(z, k) for k in KNOTS]
        slopes = [(vals[i + 1] - vals[i]) / (KNOTS[i + 1] - KNOTS[i]) for i in range(len(KNOTS) - 1)]
        # f_z(M) = vals[0] + s0*(M - k0) + sum_k (s_k - s_{k-1}) relu(M - k_k), only when charge == z
        W0[0, cz] += vals[0] - slopes[0] * KNOTS[0]
        # unit giving M * [charge == z]
        row = np.zeros(n); row[idx['mass']] = 1.0; row[cz] = BIG
        W1.append(row); b1.append(-BIG); W2.append(slopes[0])
        for i in range(1, len(slopes)):
            row = np.zeros(n); row[idx['mass']] = 1.0; row[cz] = BIG
            W1.append(row); b1.append(-BIG - KNOTS[i]); W2.append(slopes[i] - slopes[i - 1])

    # residue-composition correction, centred on the average composition
    mean_dev = sum(FREQ[a] * (SIZE[a] - 1.0) for a in SIZE) / sum(FREQ.values())
    for a, p in SIZE.items():
        W0[0, idx['n_' + a]] += K_SIZE * (p - 1.0)
    W0[0, idx['length']] += -K_SIZE * mean_dev

    return {
        'W0': W0, 'b': b,
        'W1': np.array(W1), 'b1': np.array(b1), 'W2': np.array(W2).reshape(1, -1),
    }
