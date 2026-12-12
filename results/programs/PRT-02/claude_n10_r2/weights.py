"""Hand-set model of peptide-ion collision cross section (timsTOF, N2, Mason-Schamp).

prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)

Structure
---------
1. A size trend per charge state: CCS_z(M) = CCS_z(M_ref) * (M / M_ref) ** p_z.
   Each trend is written as a piecewise-linear curve in mass, realised by hidden
   ReLU units that are "gated" by the one-hot charge: relu(M - knot - BIG*(1-is_z))
   is zero for every other charge because BIG exceeds any peptide mass.
2. A composition correction in the spirit of intrinsic amino-acid size parameters
   (Valentine/Clemmer): at fixed mass, aliphatic hydrophobic residues (I, L, V)
   make an ion bigger, polar/charged residues (D, N, S, H, K, R, E) make it smaller.
   Linearised: delta = K_RES * sum_X n_X * (d_X - mean d).
"""
import numpy as np

# ---- size trend per charge: (CCS at reference mass, reference mass, exponent) ----
TREND = {
    2: (404.0, 1500.0, 0.48),
    3: (500.0, 1800.0, 0.55),
    4: (732.0, 2800.0, 0.55),
}
KNOTS = [0.0, 800.0, 1200.0, 1600.0, 2000.0, 2500.0, 3000.0, 3600.0, 4300.0, 5200.0, 6500.0]
BIG = 20000.0

# ---- composition: fractional size-parameter deviations per residue ----
ISP_DEV = {
    'I': 0.10, 'L': 0.09, 'V': 0.06, 'F': 0.04, 'M': 0.03, 'W': 0.02, 'Y': 0.00,
    'A': 0.00, 'C': -0.01, 'P': -0.01, 'T': -0.03, 'G': -0.03, 'Q': -0.03,
    'S': -0.05, 'E': -0.04, 'N': -0.05, 'K': -0.04, 'R': -0.04, 'H': -0.05, 'D': -0.07,
}
# approximate residue frequencies in human tryptic peptides (for centering)
FREQ = {
    'L': .100, 'A': .070, 'G': .065, 'S': .080, 'E': .070, 'V': .065, 'K': .065,
    'R': .060, 'T': .055, 'D': .050, 'I': .045, 'P': .050, 'Q': .045, 'N': .040,
    'F': .040, 'Y': .030, 'H': .025, 'M': .020, 'C': .020, 'W': .012,
}
K_RES = 28.0   # A^2 per residue per unit of size-parameter deviation (~ CCS / length)


def trend(z, m):
    a, mref, p = TREND[z]
    return a * (np.asarray(m, float) / mref) ** p


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    W0 = np.zeros((1, nf))
    b = np.zeros(1)
    W1, b1, W2 = [], [], []

    # piecewise-linear interpolation of each trend between knots
    lo = 500.0  # value at mass = KNOTS[1]-ish anchored via intercept
    for z in (2, 3, 4):
        gate = idx['charge_is_%d' % z]
        pts = np.array(KNOTS[1:])
        vals = trend(z, pts)
        slopes = np.diff(vals) / np.diff(pts)
        slopes = np.concatenate([[slopes[0]], slopes])  # segment below first knot extends linearly
        # intercept: value extrapolated to mass 0 along the first segment
        intercept = vals[0] - slopes[0] * pts[0]
        W0[0, gate] += intercept
        knots = np.concatenate([[0.0], pts[:-1]])
        dslope = np.diff(np.concatenate([[0.0], slopes]))
        for k, ds in zip(knots, dslope):
            w = np.zeros(nf)
            w[idx['mass']] = 1.0
            w[gate] = BIG
            W1.append(w)
            b1.append(-k - BIG)
            W2.append(ds)

    # composition correction (charge independent)
    mean_dev = sum(FREQ[a] * ISP_DEV[a] for a in FREQ) / sum(FREQ.values())
    for a, d in ISP_DEV.items():
        W0[0, idx['n_' + a]] += K_RES * (d - mean_dev)

    return {
        'W0': W0,
        'b': b,
        'W1': np.array(W1),
        'b1': np.array(b1),
        'W2': np.array(W2)[None, :],
    }
