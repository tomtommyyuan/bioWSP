"""Hand-set model of peptide-ion collision cross section (N2, TIMS, Mason-Schamp), no training.

prediction = f_z(mass) + sum_i n_i * c_i

* f_z(mass): CCS of a typical tryptic peptide of that mass at charge z.
  Start from a compact sphere: radius = (v * M * 3 / (4 pi))^(1/3), with v = 1.23 A^3/Da (normal
  peptide/protein density), plus an effective N2 collision radius of about 3.8 A:
      C(M) = pi * (0.6648 * M^(1/3) + 3.8)^2
  This lines up with where the 2+ ridge sits on a timsTOF (1/K0 about 0.85 at m/z 500 and about
  1.15 at m/z 1000). Higher charges have more Coulomb repulsion, so the ions stretch out: they get
  a shape factor that grows with mass (3+: 1.04 -> 1.20, 4+: 1.08 -> 1.31).
  Each f_z is a piecewise-linear interpolation through knots in mass. It is built from ReLU units
  that are gated by charge: relu(M - k + BIG*(charge_is_z - 1)).
* c_i: residue-specific size increments, in the spirit of intrinsic size parameters (Valentine,
  Counterman & Clemmer 1999) and residue volume per unit mass. Aliphatic/hydrophobic residues
  (L, I, V) make the ion bigger than its mass suggests. Dense polar residues (D, N, S, E, H) and
  CAM-Cys make it smaller. Each value is centred on the average residue, so the composition only
  shifts the prediction around the trend.
"""
import numpy as np

# ---- physical/base constants -------------------------------------------------
V_PER_DA = 1.23          # A^3 per Da (partial specific volume ~0.74 cm^3/g)
R_GAS = 3.8              # effective added collision radius in N2, A
C_RAD = (V_PER_DA * 3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)

KNOTS = np.array([500., 800., 1100., 1400., 1700., 2000., 2400., 2800., 3300.,
                  3900., 4600., 5400., 6400.])

# shape factor relative to a compact globule, per charge, as (mass, factor) anchor points
SHAPE = {
    2: [(500, 1.00), (2000, 1.00), (3000, 0.99), (6400, 0.98)],
    3: [(500, 1.03), (1000, 1.04), (1500, 1.08), (2000, 1.11), (2500, 1.13), (3000, 1.15),
        (4000, 1.18), (5000, 1.20), (6400, 1.21)],
    4: [(500, 1.06), (1500, 1.08), (2000, 1.14), (2500, 1.18), (3000, 1.21), (4000, 1.26),
        (5000, 1.29), (6400, 1.31)],
}

# relative intrinsic size of residues (blend of IMS intrinsic size parameters and
# residue volume per mass); centred later on a typical human tryptic composition
SIZE = {'L': 1.12, 'I': 1.10, 'V': 1.07, 'F': 1.03, 'M': 1.03, 'A': 1.00, 'K': 1.00,
        'Y': 0.98, 'W': 0.98, 'P': 0.99, 'T': 0.97, 'Q': 0.96, 'G': 0.96, 'C': 0.95,
        'R': 0.95, 'H': 0.93, 'E': 0.94, 'N': 0.93, 'S': 0.94, 'D': 0.92}
FREQ = {'L': 9.9, 'A': 7.0, 'G': 6.6, 'S': 8.3, 'E': 7.1, 'V': 6.0, 'P': 6.3, 'K': 5.7,
        'R': 5.6, 'T': 5.4, 'D': 4.7, 'I': 4.3, 'Q': 4.8, 'N': 3.6, 'F': 3.7, 'Y': 2.7,
        'H': 2.6, 'M': 2.1, 'C': 2.3, 'W': 1.2}
CCS_PER_RESIDUE = 32.0   # typical CCS / length for tryptic peptide ions, A^2


# small global calibration: the physical anchors put the scale here or slightly lower, while the
# stated training mean/median (473/449) put it slightly higher; 1.025 sits in between
GLOBAL_SCALE = 1.025


def compact_ccs(m):
    return GLOBAL_SCALE * np.pi * (C_RAD * np.cbrt(m) + R_GAS) ** 2


def f_charge(z, m):
    pts = np.array(SHAPE[z], dtype=float)
    return compact_ccs(m) * np.interp(m, pts[:, 0], pts[:, 1])


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    BIG = 1.0e5

    W0 = np.zeros((1, nf))
    b = np.zeros(1)
    rows, b1, w2 = [], [], []

    # charge-gated piecewise-linear mass trends
    for z in (2, 3, 4):
        cz = idx['charge_is_%d' % z]
        v = f_charge(z, KNOTS)
        slopes = np.diff(v) / np.diff(KNOTS)
        W0[0, cz] += v[0]
        prev = 0.0
        for j in range(len(KNOTS) - 1):
            r = np.zeros(nf)
            r[idx['mass']] = 1.0
            r[cz] = BIG
            rows.append(r)
            b1.append(-KNOTS[j] - BIG)
            w2.append(slopes[j] - prev)
            prev = slopes[j]

    # composition increments
    tot = sum(FREQ.values())
    pbar = sum(SIZE[a] * FREQ[a] for a in SIZE) / tot
    for a, p in SIZE.items():
        W0[0, idx['n_' + a]] = CCS_PER_RESIDUE * (p - pbar)

    return {
        'W0': W0,
        'b': b,
        'W1': np.array(rows),
        'b1': np.array(b1),
        'W2': np.array(w2)[None, :],
    }
