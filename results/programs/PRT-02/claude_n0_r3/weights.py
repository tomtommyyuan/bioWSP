"""Hand-written model of the TIMS collision cross section (N2, A^2) of tryptic peptide ions.

Structure
---------
CCS = f_z(M_eff), a separate smooth curve for each charge z = 2, 3, 4, written as a
piecewise-linear interpolation in a ReLU hidden layer.  Every hidden unit is gated to one
charge state by adding BIG * (charge_is_z - 1) to its pre-activation.

M_eff is the neutral mass corrected for composition: residues that are bulky for their
mass (Leu, Ile, Val, Lys, Ala, Phe) count as heavier, dense residues (Asp, Asn, Ser, Glu,
Gly, carbamidomethyl-Cys) as lighter, using residue volumes (Zamyatnin 1972) divided by the
mean volume/mass ratio of human proteins.  The correction is applied at strength ALPHA.

f_2(M) = 415 *(M / 1400) ** 0.49            (doubly charged: compact, gas-offset power law)
f_3(M) = f_2(M) * r_3(M), f_4(M) = f_2(M) * r_4(M), with r_z > 1 rising with mass
(Coulomb-driven elongation / helices for the higher charge states).
For 3+ and 4+ the effective mass is lowered for excess Pro and Gly (helix breakers -> more
compact conformers).
"""
import numpy as np

# residue volumes (A^3, Zamyatnin 1972); C is carbamidomethylated (+57 Da, ~ +57 A^3)
VOL = dict(G=60.1, A=88.6, S=89.0, C=108.5 + 57.0, D=111.1, P=112.7, N=114.1, T=116.1,
           E=138.4, V=140.0, Q=143.8, H=153.2, M=162.9, I=166.7, L=166.7, K=168.6,
           R=173.4, F=189.9, Y=193.6, W=227.8)
# monoisotopic residue masses (Da), C carbamidomethylated
MASS = dict(G=57.02146, A=71.03711, S=87.03203, C=160.03065, D=115.02694, P=97.05276,
            N=114.04293, T=101.04768, E=129.04259, V=99.06841, Q=128.05858, H=137.05891,
            M=131.04049, I=113.08406, L=113.08406, K=128.09496, R=156.10111, F=147.06841,
            Y=163.06333, W=186.07931)
# approximate amino-acid frequencies of the human proteome (%)
FREQ = dict(L=9.9, S=8.3, E=7.1, A=7.0, G=6.6, V=6.0, P=6.3, K=5.7, R=5.6, T=5.4, D=4.7,
            I=4.3, Q=4.8, N=3.6, F=3.6, Y=2.7, H=2.6, C=2.3, M=2.1, W=1.2)

ALPHA = 0.6          # strength of the volume-per-mass composition correction
BIG = 1.0e5          # gate constant

# per excess residue (relative to its proteome frequency) mass shift, Da, for 3+ / 4+
HELIX_SHIFT = {3: dict(P=-35.0, G=-17.0), 4: dict(P=-40.0, G=-20.0)}

KNOTS = np.array([500., 700., 900., 1100., 1300., 1500., 1750., 2000., 2300., 2650., 3000.,
                  3500., 4000., 4700., 5500., 6500.])


def f2(m):
    return 415.0 * (m / 1400.0) ** 0.49


RATIO = {
    2: ([500., 7000.], [1.0, 1.0]),
    3: ([500., 1000., 1500., 2000., 3000., 4000., 6000., 7000.],
        [1.05, 1.06, 1.08, 1.10, 1.135, 1.155, 1.17, 1.17]),
    4: ([500., 1500., 2000., 3000., 4000., 6000., 7000.],
        [1.13, 1.15, 1.18, 1.21, 1.23, 1.25, 1.25]),
}


def curve(z, m):
    xs, ys = RATIO[z]
    return f2(m) * np.interp(m, xs, ys)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)

    rho = sum(FREQ[a] * VOL[a] for a in FREQ) / sum(FREQ[a] * MASS[a] for a in FREQ)

    # linear map x -> M_eff (mass + composition correction)
    meff = np.zeros(nf)
    meff[idx['mass']] = 1.0
    for a in VOL:
        meff[idx['n_' + a]] += ALPHA * (VOL[a] / rho - MASS[a])

    W0 = np.zeros((1, nf))
    b = np.zeros(1)
    W1, b1, W2 = [], [], []

    for z in (2, 3, 4):
        gate = idx['charge_is_%d' % z]
        pre = meff.copy()
        if z in HELIX_SHIFT:
            for a, d in HELIX_SHIFT[z].items():
                frac = FREQ[a] / 100.0
                pre[idx['n_' + a]] += d
                pre[idx['length']] -= d * frac
        vals = curve(z, KNOTS)
        slopes = np.diff(vals) / np.diff(KNOTS)          # slope of each segment
        slopes = np.append(slopes, slopes[-1])           # extrapolate past last knot
        # base unit: relu(M_eff) when gate is on -> linear extrapolation below first knot
        s0 = slopes[0]
        W0[0, gate] += vals[0] - s0 * KNOTS[0]
        w = pre.copy(); w[gate] += BIG
        W1.append(w); b1.append(-BIG); W2.append(s0)
        prev = s0
        for k in range(1, len(KNOTS)):
            w = pre.copy(); w[gate] += BIG
            W1.append(w); b1.append(-BIG - KNOTS[k]); W2.append(slopes[k] - prev)
            prev = slopes[k]

    return dict(W0=W0, b=b, W1=np.array(W1), b1=np.array(b1), W2=np.array(W2)[None, :])
