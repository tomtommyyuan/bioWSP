"""Hand-set convolutional model of intrinsic disorder (no training).

Ingredients (all from the literature, written down as constants):
  * TOP-IDP disorder propensity scale (Campen et al. 2008), averaged over
    windows of three sizes (local / domain-scale context).
  * Uversky charge-hydropathy rule: disorder when mean normalized
    Kyte-Doolittle hydropathy H is low relative to mean |net charge| R,
    boundary 2.785*H - R - 1.151 = 0, which is linear in H and |R|.
  * Hydrophobic clusters (dense I/L/V/F/M/W/Y stretches) mark folded cores.
  * Polar/low-complexity enrichment in P, E, S, Q, K marks disorder.
  * Chain termini are more often disordered.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP (Campen et al., 2008): higher = more disorder-promoting.
TOP_IDP = {
    "W": -0.884, "F": -0.697, "Y": -0.510, "I": -0.486, "M": -0.397,
    "L": -0.326, "V": -0.121, "N": 0.007, "C": 0.02, "T": 0.059,
    "A": 0.06, "G": 0.166, "R": 0.180, "D": 0.192, "H": 0.303,
    "Q": 0.318, "K": 0.586, "S": 0.341, "E": 0.736, "P": 0.987,
}

# Kyte-Doolittle hydropathy.
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2,
}

CHARGE = {"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0}
HYDROPHOBIC_CORE = set("ILVFMWY")
POLAR_DISORDER = set("PESQK")


def _vec(fn):
    return np.array([fn(a) for a in AA], dtype=float)


def _filter(weight, bias, pool, window):
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias),
            "pool": pool, "window": int(window)}


def build(features, classes):
    filters = []
    coef = []  # contribution to the "disordered minus ordered" score

    # 1-3: TOP-IDP propensity, shifted positive so the relu is the identity,
    # mean-pooled (over residues that exist) at three scales.
    prop = _vec(lambda a: TOP_IDP[a] + 1.0)[None, :]
    for window, c in ((15, 0.6), (31, 1.0), (61, 1.0)):
        filters.append(_filter(prop, 0.0, "mean", window))
        coef.append(c)

    # 4: normalized hydropathy (0..1), mean over 51 residues (Uversky window).
    hyd = _vec(lambda a: (KD[a] + 4.5) / 9.0)[None, :]
    filters.append(_filter(hyd, 0.0, "mean", 51))
    coef.append(-2.785 * 0.6)

    # 5-6: |mean net charge| over 31 residues = relu(q) + relu(-q), smoothed.
    w = 31
    q = _vec(lambda a: CHARGE.get(a, 0.0) / w)
    filters.append(_filter(np.tile(q, (w, 1)), 0.0, "mean", 21))
    coef.append(0.6)
    filters.append(_filter(np.tile(-q, (w, 1)), 0.0, "mean", 21))
    coef.append(0.6)

    # 7: terminal proximity: fraction of a 31-wide window lying past the chain
    # end (0 inside, up to ~0.5 at the end), mean-smoothed over 41.
    w = 31
    filters.append(_filter(np.full((w, 20), -1.0 / w), 1.0, "mean", 41))
    coef.append(0.5)

    # 8: hydrophobic cluster: fraction of big hydrophobics in a 9-mer above
    # 0.4, max over 15 residues -> folded core nearby.
    w = 9
    hc = _vec(lambda a: (1.0 / w) if a in HYDROPHOBIC_CORE else 0.0)
    filters.append(_filter(np.tile(hc, (w, 1)), -0.3, "max", 15))
    coef.append(-1.2)

    # 9: polar / low-complexity enrichment: fraction of P,E,S,Q,K in a
    # 21-mer above 0.45, smoothed.
    w = 21
    pc = _vec(lambda a: (1.0 / w) if a in POLAR_DISORDER else 0.0)
    filters.append(_filter(np.tile(pc, (w, 1)), -0.40, "mean", 11))
    coef.append(0.8)

    # 10: complete absence of aromatic/aliphatic anchors over a long stretch:
    # fraction of big hydrophobics in 31-mer below 0.15 -> disorder.
    w = 31
    hl = _vec(lambda a: (-1.0 / w) if a in HYDROPHOBIC_CORE else 0.0)
    filters.append(_filter(np.tile(hl, (w, 1)), 0.22, "mean", 15))
    coef.append(1.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = coef
    b = np.zeros(2)
    if list(classes) != ["ordered", "disordered"]:
        idx = {c: i for i, c in enumerate(classes)}
        V2 = np.zeros_like(V)
        V2[idx["disordered"]] = V[1]
        V = V2
    return {"filters": filters, "V": V, "b": b}
