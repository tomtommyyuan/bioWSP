import numpy as np

# ---------------------------------------------------------------------------
# Hand-set model of peptide-ion CCS (N2, timsTOF) in square angstroms.
#
# Backbone: per charge state z, a power law in neutral mass
#     CCS_z(M) = A_z * (M / M0_z) ** B_z
# realised as a piecewise-linear interpolant (ReLU hinges gated by charge).
# On top: a linear composition correction from residue intrinsic size
# parameters (hydrophobic aliphatic residues sit outside -> larger CCS per
# mass; polar / acidic / sulphur residues pack densely -> smaller).
# ---------------------------------------------------------------------------

# (A_z, M0_z, B_z) : CCS at reference mass M0 and exponent
POWER = {
    2: (360.0, 1200.0, 0.58),
    3: (512.4, 2000.0, 0.45),
    4: (690.0, 2800.0, 0.47),
}
SCALE = {2: 1.0, 3: 1.045, 4: 1.09}     # per-charge multiplicative tweak
OFFSET = {2: 0.0, 3: 0.0, 4: 0.0}    # per-charge additive tweak

KNOTS = [500.0, 900.0, 1300.0, 1700.0, 2200.0, 2800.0, 3500.0, 4500.0, 6000.0]

# intrinsic size parameters (relative CCS contribution per residue, ~1 = average)
ISP = {
    'A': 1.00, 'C': 0.90, 'D': 0.89, 'E': 0.92, 'F': 1.02, 'G': 0.95,
    'H': 0.94, 'I': 1.10, 'K': 0.98, 'L': 1.11, 'M': 1.01, 'N': 0.92,
    'P': 0.98, 'Q': 0.95, 'R': 0.98, 'S': 0.94, 'T': 0.97, 'V': 1.06,
    'W': 1.00, 'Y': 0.96,
}
# approximate residue frequencies in human tryptic peptides (for centring)
FREQ = {
    'A': 7.0, 'C': 2.3, 'D': 4.7, 'E': 7.1, 'F': 3.7, 'G': 6.6, 'H': 2.6,
    'I': 4.3, 'K': 5.7, 'L': 10.0, 'M': 2.1, 'N': 3.6, 'P': 6.3, 'Q': 4.8,
    'R': 5.6, 'S': 8.3, 'T': 5.4, 'V': 6.0, 'W': 1.2, 'Y': 2.7,
}
PER_RES = 22.0   # A^2 per residue scale for the ISP correction
BIG = 1.0e5


def curve(z, m):
    A, M0, B = POWER[z]
    return SCALE[z] * A * (m / M0) ** B + OFFSET[z]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)

    rows, b1, w2 = [], [], []
    for z in (2, 3, 4):
        gate = idx['charge_is_%d' % z]
        ks = KNOTS
        vals = [curve(z, k) for k in ks]
        slopes = [(vals[i + 1] - vals[i]) / (ks[i + 1] - ks[i]) for i in range(len(ks) - 1)]
        # value at first knot + first slope, gated by charge (linear part)
        # unit 0: relu(M - 0) gated -> gives M*is_z ; unit const via W0 on is_z
        # f(M) = vals0 + s0*(M-k0) + sum_i (s_i - s_{i-1}) relu(M - k_i)
        W0[0, gate] += vals[0] - slopes[0] * ks[0]
        r = np.zeros(n); r[idx['mass']] = 1.0; r[gate] = BIG
        rows.append(r); b1.append(-BIG); w2.append(slopes[0])
        for i in range(1, len(slopes)):
            r = np.zeros(n); r[idx['mass']] = 1.0; r[gate] = BIG
            rows.append(r); b1.append(-BIG - ks[i]); w2.append(slopes[i] - slopes[i - 1])

    # composition correction, centred on typical composition
    tot = sum(FREQ.values())
    mean_isp = sum(ISP[a] * FREQ[a] for a in ISP) / tot
    for a, v in ISP.items():
        W0[0, idx['n_' + a]] += PER_RES * (v - mean_isp)

    return {
        'W0': W0, 'b': b,
        'W1': np.array(rows), 'b1': np.array(b1), 'W2': np.array(w2)[None, :],
    }
