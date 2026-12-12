import re
import numpy as np

# Hand-set linear model: HCC vs liver cirrhosis from the serum N-glycome.
# Every weight is a prior from the literature on serum N-glycosylation in chronic liver disease:
#  * HCC (vs cirrhosis): more branching (tri-/tetra-antennary, mostly from liver acute-phase proteins),
#    more fucosylated triantennary (GlycoHCCTest "NA3Fb"), more antennary multi-fucosylation (sialyl-Lewis X),
#    slightly more core-fucosylated biantennary (fucosylated haptoglobin / AFP-L3-type changes),
#    a little more oligomannose.
#  * Cirrhosis: marked rise of IgG-derived bisected and agalactosylated glycans (GlycoCirrhoTest "NGA2FB"),
#    driven by hypergammaglobulinaemia and liver-function loss; HCC patients on average have less advanced
#    cirrhosis, so these glycans point away from HCC.


def _parse(name):
    def g(tag):
        m = re.search(r'(?<![A-Za-z])' + tag + r'(?:\[[^\]]*\])?\((\d+)\)', name)
        return int(m.group(1)) if m else 0
    return g('Hex'), g('HexNAc'), g('dHex'), g('NeuAc')


def _weight(H, N, F, S):
    # oligomannose
    if N == 2:
        return 0.15
    # hybrid / truncated (N == 3): no clear direction
    if N == 3:
        return 0.0
    # biantennary family
    if N == 4:
        if H <= 4:  # agalactosylated / monogalactosylated (IgG G0/G1 type) -> cirrhosis
            w = {3: -0.4, 4: -0.25}[H]
            if F >= 1:
                w *= 1.6
            if S >= 1:
                w *= 0.6
            return w
        if H >= 6:  # extra hexose on a biantennary core: unclear structure, no prior
            return 0.0
        # fully galactosylated biantennary
        if F >= 2:
            return 0.7 if S >= 1 else 0.35  # antenna fucose (Lewis / sialyl-Lewis X)
        if F == 1:
            return {0: 0.0, 1: 0.2, 2: 0.3}.get(S, 0.2)
        return {0: -0.1, 1: 0.0, 2: -0.2}.get(S, 0.0)
    if N == 5:
        if H >= 6:  # triantennary, fully galactosylated
            base = {0: 0.1, 1: 0.25, 2: 0.45, 3: 0.55}.get(S, 0.5)
            if F >= 2:
                return 1.0
            if F == 1:
                return base + 0.55 if S >= 1 else 0.3
            return base
        # H <= 5 with 5 HexNAc: bisected biantennary (mostly IgG) -> cirrhosis
        if H == 5:
            w = -0.4 if S == 0 else -0.35
            if F >= 1:
                w -= 0.25
            return w
        # H3/H4 N5: agalactosylated / monogalactosylated bisected (NGA2FB family): strongest cirrhosis marker
        w = -0.6
        if F >= 1:
            w -= 0.4
        if S >= 1:
            w *= 0.5
        return w
    if N == 6:
        if H >= 7:  # tetra-antennary
            base = {1: 0.2, 2: 0.5, 3: 0.5, 4: 0.5}.get(S, 0.4)
            return base + (0.3 if F >= 1 else 0.0)
        # H6N6: bisected triantennary / partially galactosylated tetra-antennary
        return 0.3 if F >= 1 else 0.15
    return 0.0


def build(features, classes):
    d = len(features)
    w = np.zeros(d)
    for i, f in enumerate(features):
        w[i] = _weight(*_parse(f))
    scale = 0.35
    W0 = np.zeros((2, d))
    ci = {c: i for i, c in enumerate(classes)}
    W0[ci['hcc']] = scale * w / 2
    W0[ci['lc']] = -scale * w / 2
    b = np.zeros(2)
    b[ci['hcc']] = 0.5  # HCC is the majority class (~73% in training)
    b[ci['lc']] = -0.5
    return {'W0': W0, 'b': b}
