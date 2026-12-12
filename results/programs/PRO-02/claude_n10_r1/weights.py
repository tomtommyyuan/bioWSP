import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP disorder propensity scale (Campen et al. 2008): positive = disorder-promoting.
TOP_IDP = {
    'W': -0.884, 'F': -0.697, 'Y': -0.510, 'I': -0.486, 'M': -0.397, 'L': -0.326,
    'V': -0.121, 'N': 0.007, 'C': 0.020, 'T': 0.059, 'A': 0.060, 'G': 0.166,
    'R': 0.180, 'D': 0.192, 'H': 0.303, 'Q': 0.318, 'K': 0.586, 'S': 0.341,
    'E': 0.736, 'P': 0.987,
}
# Kyte-Doolittle hydropathy, used for a "hydrophobic core" detector.
KD = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5, 'S': -0.8,
    'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}
CHARGE = {'K': 1.0, 'R': 1.0, 'D': -1.0, 'E': -1.0}

# Weights of each feature in the disorder score (tunable constants).
CFG = dict(
    w_m15=0.2, w_m41=0.8, w_m97=9.0,
    w_ordcore=-3.0, ordcore_bias=0.12,
    w_term=0.10,
    w_charge=4.0,
    w_lc=0.15,
    w_core=-0.5,
    lc_thresh=7.0,
    offset=-11.3,
)


def _vec(scale, default=0.0):
    return np.array([scale.get(a, default) for a in AA], dtype=float)


def build(features, classes, cfg=None):
    c = dict(CFG)
    if cfg:
        c.update(cfg)
    prop = _vec(TOP_IDP)
    filters, v = [], []

    def add(weight, bias, pool, window, coef):
        filters.append(dict(weight=np.asarray(weight, dtype=float), bias=float(bias),
                            pool=pool, window=int(window)))
        v.append(coef)

    # 1-3: multi-scale mean disorder propensity. bias +1 keeps relu linear; offset cancels into b.
    add(prop[None, :], 1.0, "mean", 15, c['w_m15'])
    add(prop[None, :], 1.0, "mean", 41, c['w_m41'])
    # long scale: 32-wide average then 65-wide mean (~97 residues)
    add(np.tile(prop / 32.0, (32, 1)), 1.0, "mean", 65, c['w_m97'])

    # ordered core nearby: a 32-residue stretch with low mean propensity, spread over 65 residues.
    add(np.tile(-prop / 32.0, (32, 1)), c['ordcore_bias'], "max", 65, c['w_ordcore'])

    # 4: terminal proximity: number of window positions past the end of the chain.
    add(-np.ones((32, 20)), 32.0, "mean", 65, c['w_term'])

    # 5-6: net charge over 21 residues (either sign) -> disorder (Uversky charge/hydropathy).
    ch = _vec(CHARGE) / 32.0
    add(np.tile(ch, (32, 1)), 0.0, "mean", 33, c['w_charge'])
    add(np.tile(-ch, (32, 1)), 0.0, "mean", 33, c['w_charge'])

    # 7+: low-complexity / compositional bias: one residue type over-represented in 21 residues.
    for aa in "PSGQEKARDNT":
        w = np.zeros((21, 20))
        w[:, AA.index(aa)] = 1.0
        add(w, -c['lc_thresh'], "max", 9, c['w_lc'])

    # hydrophobic core: strongly hydrophobic 11-residue stretch -> order, spread by max pool.
    kd = _vec(KD) / 11.0
    add(np.tile(kd, (11, 1)), -1.0, "max", 21, c['w_core'])

    K = len(filters)
    V = np.zeros((2, K))
    di = list(classes).index("disordered") if classes is not None and "disordered" in classes else 1
    V[di] = np.array(v)
    b = np.zeros(2)
    b[di] = c['offset']  # sets the decision threshold only; does not change the ranking
    return dict(filters=filters, V=V, b=b)
