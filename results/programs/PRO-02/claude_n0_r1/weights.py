"""Hand-set convolutional disorder predictor (no training).

Score(t) = sum of interpretable windowed sequence features, each a well-known
determinant of intrinsic disorder:
  1. TOP-IDP disorder-propensity scale averaged over 3 window sizes.
  2. Uversky charge-hydropathy rule: low mean hydropathy and high |net charge|.
  3. Hydrophobic / aromatic clusters (folded cores) -> ordered.
  4. Compositional bias / low complexity (P, S, Q, E, G, K, ... runs) -> disordered.
  5. Proximity to the chain termini -> disordered.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP (Campen et al. 2008), higher = more disorder-promoting
TOP_IDP = dict(W=-0.884, F=-0.697, Y=-0.510, I=-0.486, M=-0.397, L=-0.326,
               V=-0.121, N=0.007, C=0.020, T=0.059, A=0.060, G=0.166,
               R=0.180, D=0.192, H=0.303, Q=0.318, K=0.586, S=0.341,
               E=0.736, P=0.987)

# Kyte-Doolittle hydropathy
KD = dict(A=1.8, C=2.5, D=-3.5, E=-3.5, F=2.8, G=-0.4, H=-3.2, I=4.5, K=-3.9,
          L=3.8, M=1.9, N=-3.5, P=-1.6, Q=-3.5, R=-4.5, S=-0.8, T=-0.7,
          V=4.2, W=-0.9, Y=-1.3)

CHARGE = dict(K=1.0, R=1.0, D=-1.0, E=-1.0, H=0.0)


def _vec(d, default=0.0):
    return np.array([d.get(a, default) for a in AA], dtype=float)


def _filt(weight, bias, pool="none", window=1):
    weight = np.asarray(weight, dtype=float)
    if weight.ndim == 1:
        weight = weight[None, :]
    return dict(weight=weight, bias=float(bias), pool=pool, window=int(window))


def build(features, classes):
    filters = []
    vdis = []      # weight on the "disordered" row (ordered row stays 0)
    offset = 0.0   # constant removed from b so that bias shifts cancel

    def add(f, v, const_shift=0.0):
        nonlocal offset
        filters.append(f)
        vdis.append(v)
        offset += v * const_shift

    top = _vec(TOP_IDP)
    kd_norm = (_vec(KD) + 4.5) / 9.0           # 0..1 as in Uversky 2000
    charge = _vec(CHARGE)

    # ---- 1. TOP-IDP propensity, exact window means (pool over existing residues)
    SH = 3.0  # keeps relu in its linear regime
    add(_filt(top, SH, "mean", 15), 4.0, SH)
    add(_filt(top, SH, "mean", 41), 7.0, SH)
    add(_filt(top, SH, "mean", 65), 4.0, SH)

    # ---- 2. Charge-hydropathy (Uversky): disordered if 2.785<H> - |<R>| - 1.151 < 0
    # mean hydropathy over 41 residues (linear term)
    add(_filt(kd_norm, SH, "mean", 41), -2.785 * 3.0, SH)
    # |net charge| over a 31-residue window: relu(+q) + relu(-q), then smoothed
    w31 = np.tile(charge / 31.0, (31, 1))
    add(_filt(w31, 0.0, "mean", 15), 3.0)
    add(_filt(-w31, 0.0, "mean", 15), 3.0)
    # strongly charged stretches (beyond ~0.15 net) get an extra boost
    add(_filt(w31, -0.15, "mean", 15), 4.0)
    add(_filt(-w31, -0.15, "mean", 15), 4.0)

    # ---- 3. Hydrophobic / aromatic clusters -> folded core
    hyd = _vec(dict(I=1.0, L=1.0, V=1.0, F=1.2, W=1.3, Y=0.8, M=0.8, C=0.8,
                    A=0.3, T=0.1, H=0.2, G=0.0))
    w9 = np.tile(hyd / 9.0, (9, 1))
    add(_filt(w9, -0.35, "max", 21), -4.0)
    add(_filt(w9, -0.35, "mean", 41), -6.0)
    # aromatic/bulky (W, F, Y) density in a wider window: hallmark of folded domains
    aro = _vec(dict(W=1.0, F=1.0, Y=1.0))
    add(_filt(aro, 0.0, "mean", 41), -8.0)
    # cysteine density (disulfide-rich extracellular domains are ordered)
    cys = _vec(dict(C=1.0))
    add(_filt(cys, 0.0, "mean", 31), -6.0)

    # ---- 4. Compositional bias / low complexity
    lc = dict(P=0.18, S=0.20, Q=0.15, E=0.20, G=0.20, K=0.20, R=0.18, A=0.25,
              N=0.15, D=0.18, T=0.18, H=0.12)
    w21 = 21
    for a, thr in lc.items():
        one = np.zeros(20)
        one[AA.index(a)] = 1.0 / w21
        add(_filt(np.tile(one, (w21, 1)), -thr, "mean", 11), 5.0)
    # pairs typical of disordered low complexity: PS/PT/PG, RG/RS, SG, EK
    pairs = ["PST", "RGS", "SG", "EK", "PEK", "QN"]
    for p in pairs:
        v = np.zeros(20)
        for a in p:
            v[AA.index(a)] = 1.0 / w21
        thr = 0.30 + 0.12 * (len(p) - 1)
        add(_filt(np.tile(v, (w21, 1)), -thr, "mean", 11), 4.0)

    # ---- 5. Chain termini: count of existing residues in a 31 window
    ones = np.full((31, 20), -1.0 / 31.0)
    add(_filt(ones, 1.0, "none", 1), 3.0)
    add(_filt(ones, 1.0, "mean", 65), 4.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(vdis)
    b = np.array([0.0, -offset])
    return dict(filters=filters, V=V, b=b)
