"""Hand-written disorder model (no training). See FINAL.md."""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# TOP-IDP disorder propensity scale (Campen et al., 2008): positive = disorder-promoting.
TOP_IDP = {
    'W': -0.884, 'F': -0.697, 'Y': -0.510, 'I': -0.486, 'M': -0.397, 'L': -0.326,
    'V': -0.121, 'N': 0.007, 'C': 0.020, 'T': 0.059, 'A': 0.060, 'G': 0.166,
    'R': 0.180, 'D': 0.192, 'H': 0.303, 'Q': 0.318, 'K': 0.586, 'S': 0.341,
    'E': 0.736, 'P': 0.987,
}

# Hydrophobic-core indicator used to find buried clusters (order).
HYD = {
    'I': 1.0, 'L': 1.0, 'V': 1.0, 'F': 1.0, 'M': 0.8, 'W': 1.0, 'Y': 0.7, 'C': 0.7,
    'A': 0.3, 'T': 0.1, 'G': 0.0, 'H': 0.2, 'S': 0.0, 'N': 0.0, 'Q': 0.0,
    'D': -0.3, 'E': -0.3, 'K': -0.3, 'R': -0.2, 'P': -0.5,
}

CHARGE = {'K': 1.0, 'R': 1.0, 'D': -1.0, 'E': -1.0}

# Residues whose local enrichment (low-complexity runs) signals disorder.
LC_AA = "PSEQGKNDRAT"

# Weights for each feature group (scores(disordered) - scores(ordered)).
CFG = dict(
    w_top_short=0.2, w_top_mid=0.7, w_top_long=1.0, w_top_vlong=1.2,
    w_hyd=0.8, hyd_thr=2.5, w_charge=2.0, w_term=0.5, cys=0.020, w_lc=0.2, lc_thr=4.0, aux_win=65,
)


def vec(d, default=0.0):
    return np.array([d.get(a, default) for a in AA], dtype=float)


def build(features, classes, cfg=None):
    c = dict(CFG)
    if cfg:
        c.update(cfg)
    filters = []
    coef = []

    tp = dict(TOP_IDP)
    tp['C'] = c['cys']
    top = vec(tp)
    # 1-3: windowed mean of TOP-IDP at three scales (bias 1 keeps relu linear).
    for win, wk in ((11, 'w_top_short'), (31, 'w_top_mid'), (61, 'w_top_long')):
        filters.append(dict(weight=top[None, :].copy(), bias=1.0, pool="mean", window=win))
        coef.append(c[wk])
    # very long scale (~95 residues): 31-wide mean of TOP-IDP, averaged over 65.
    filters.append(dict(weight=np.tile(top / 31.0, (31, 1)), bias=1.0, pool="mean", window=65))
    coef.append(c['w_top_vlong'])

    # 4: hydrophobic clusters (order): relu(sum over 7 of HYD - 3.5), max over 15.
    h = vec(HYD)
    filters.append(dict(weight=np.tile(h, (7, 1)), bias=-c['hyd_thr'], pool="mean", window=c['aux_win']))
    coef.append(-c['w_hyd'])

    # 5-6: |net charge| over a 31-residue window, averaged over 21 (charged + low hydropathy -> IDP).
    q = vec(CHARGE)
    for s in (1.0, -1.0):
        filters.append(dict(weight=np.tile(s * q / 31.0, (31, 1)), bias=0.0, pool="mean", window=c['aux_win']))
        coef.append(c['w_charge'])

    # 7: chain-terminus detector: number of missing positions in a 31-wide window, max over 41.
    filters.append(dict(weight=np.full((31, 20), -1.0 / 31.0), bias=1.0, pool="max", window=41))
    coef.append(c['w_term'])

    # 8+: low-complexity enrichment of individual disorder-promoting residues.
    for a in LC_AA:
        w = np.zeros((21, 20))
        w[:, AA.index(a)] = 1.0
        filters.append(dict(weight=w, bias=-c['lc_thr'], pool="mean", window=c['aux_win']))
        coef.append(c['w_lc'])

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coef)
    # Decision threshold: a score of ~4.0 separates the globular core from the
    # disordered tails of p53 (hand-checked on a known sequence); only matters for sens/spec.
    b = np.array([0.0, -4.0])
    return dict(filters=filters, V=V, b=b)
