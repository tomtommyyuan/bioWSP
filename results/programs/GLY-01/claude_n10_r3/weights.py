import re
import numpy as np


def _parse(name):
    """Return counts (Hex, HexNAc, dHex, NeuAc) from a composition name."""
    def get(tag):
        m = re.search(r'(?<![A-Za-z])' + re.escape(tag) + r'(?:\[[^\]]*\])?\((\d+)\)', name)
        return int(m.group(1)) if m else 0
    return get('Hex'), get('HexNAc'), get('dHex'), get('NeuAc')


def _groups(h, n, f, s):
    """Assign a composition to trait groups with a signed membership weight."""
    g = {}
    if n == 2:                                   # oligomannose
        if h >= 5:
            g['mannose'] = 1.0
        return g
    # galactosylated biantennary: the core-fucosylation ratio A2F / A2
    if n == 4 and h == 5:
        if f >= 1:
            g['a2_fuc'] = -(1.0 if s >= 1 else 0.6) * (1.0 + 0.3 * (f >= 2))
        elif s >= 1:
            g['a2_afuc'] = 1.0
        return g
    # tri-/tetra-antennary, non-fucosylated, sialylated: liver acute-phase branching
    if ((n == 5 and h >= 6) or (n == 6 and h >= 7)) and s >= 1:
        if f == 0:
            g['branch'] = 1.0
        return g
    # agalacto / monogalacto (bisected) IgG-type glycans: cirrhosis
    if n in (4, 5) and 3 <= h <= 4 and s == 0:
        g['agal'] = -1.0
        return g
    return g


GROUP_WEIGHT = {
    'a2_fuc': 1.0,
    'a2_afuc': 0.0,
    'branch': 0.4,
    'agal': 0.3,
    'mannose': 0.0,
}


def build(features, classes):
    D = len(features)
    members = {}
    for i, name in enumerate(features):
        for k, w in _groups(*_parse(name)).items():
            members.setdefault(k, []).append((i, w))
    v = np.zeros(D)
    for k, lst in members.items():
        tot = sum(abs(w) for _, w in lst)
        for i, w in lst:
            v[i] += GROUP_WEIGHT[k] * w / tot
    ci = {c: j for j, c in enumerate(classes)}
    W0 = np.zeros((2, D))
    W0[ci['hcc']] = v / 2
    W0[ci['lc']] = -v / 2
    b = np.zeros(2)
    b[ci['hcc']] = 0.5
    b[ci['lc']] = -0.5
    return {'W0': W0, 'b': b}
