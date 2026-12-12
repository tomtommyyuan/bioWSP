"""Hand-written per-residue disorder model (no training).

Ingredients (all from the literature, set by hand):
  * TOP-IDP disorder propensity scale (Campen et al. 2008), smoothed at three window sizes;
  * Uversky charge-hydropathy rule: low mean hydropathy + high |net charge| -> disordered;
  * a "strongly disorder-promoting composition" nonlinearity (relu above a threshold);
  * hydrophobic-cluster detector (dense I/L/V/F/W/Y/M stretches -> folded core nearby);
  * protein-terminus indicator (termini are more often disordered / unresolved).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP (Campen et al., 2008); Cys nudged towards order (disulfide / metal-binding folds).
TOP_IDP = {
    'W': -0.884, 'F': -0.697, 'Y': -0.510, 'I': -0.486, 'M': -0.397, 'L': -0.326,
    'V': -0.121, 'N': 0.007, 'C': -0.20, 'T': 0.059, 'A': 0.060, 'G': 0.166,
    'R': 0.180, 'D': 0.192, 'H': 0.303, 'Q': 0.318, 'K': 0.586, 'S': 0.341,
    'E': 0.736, 'P': 0.987,
}

# Kyte-Doolittle hydropathy
KD = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
    'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
    'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}

CHARGE = {'K': 1.0, 'R': 1.0, 'D': -1.0, 'E': -1.0}
HYDROPHOBIC = set("ILVFWYM")


def _vec(table, default=0.0):
    return np.array([table.get(a, default) for a in AA], dtype=float)


def _filt(weight, bias, pool="none", window=1):
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias),
            "pool": pool, "window": int(window)}


def build(features, classes):
    top = _vec(TOP_IDP)
    kd = (_vec(KD) + 4.5) / 9.0            # 0..1
    q = _vec(CHARGE)
    hyd = np.array([1.0 if a in HYDROPHOBIC else 0.0 for a in AA])

    filters, v = [], []   # v: weight on the 'disordered' minus 'ordered' score

    # 1-3: TOP-IDP propensity, smoothed at three scales (bias 1 keeps relu linear: top >= -0.884)
    for win, wt in ((15, 1.5), (41, 2.0), (65, 1.5)):
        filters.append(_filt(top[None, :], 1.0, "mean", win))
        v.append(wt)

    # 4: mean hydropathy (Uversky): order-promoting
    filters.append(_filt(kd[None, :], 0.0, "mean", 41))
    v.append(-11.0)

    # 5-6: |net charge| over a 31-residue window, split into positive / negative parts
    w = 31
    filters.append(_filt(np.tile(q / w, (w, 1)), 0.0, "mean", 15))
    v.append(4.0)
    filters.append(_filt(np.tile(-q / w, (w, 1)), 0.0, "mean", 15))
    v.append(4.0)

    # 7: strongly disorder-promoting composition (mean TOP-IDP over 21 above ~0.25)
    w = 21
    filters.append(_filt(np.tile(top / w, (w, 1)), -0.25, "mean", 21))
    v.append(3.0)

    # 8: hydrophobic cluster (>= ~5 of 9 hydrophobic), anywhere within +-15 -> folded core
    w = 9
    filters.append(_filt(np.tile(hyd / w, (w, 1)), -0.45, "max", 31))
    v.append(-3.0)

    # 9: protein terminus: fraction of a 31-window falling outside the chain, smoothed
    w = 31
    filters.append(_filt(np.full((w, 20), -1.0 / w), 1.0, "mean", 41))
    v.append(1.5)

    v = np.array(v)
    names = [str(c).lower() for c in classes] if classes is not None else ["ordered", "disordered"]
    dis = names.index("disordered") if "disordered" in names else 1
    V = np.zeros((2, len(v)))
    V[dis] = 0.5 * v
    V[1 - dis] = -0.5 * v
    b = np.zeros(2)
    return {"filters": filters, "V": V, "b": b}
