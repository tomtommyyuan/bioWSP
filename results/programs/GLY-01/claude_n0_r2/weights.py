import re

import numpy as np


def _parse(name):
    """Return (Hex, HexNAc, dHex, NeuAc) counts from a composition name."""
    def count(tag):
        m = re.search(r'(?<![A-Za-z])' + tag + r'(?:\[[^\]]*\])?\((\d+)\)', name)
        return int(m.group(1)) if m else 0
    return count('Hex'), count('HexNAc'), count('dHex'), count('NeuAc')


def glycan_weight(name):
    """Hand-set evidence (log-odds direction, HCC positive) for one composition.

    HCC vs cirrhosis in serum N-glycome (liver-derived acute-phase glycoproteins):
      + branching (tri-/tetra-antennary, sialylated), most so when fucosylated
      + multi-fucosylation (antennary fucose / sialyl-Lewis x), the GlycoHCCTest NA3Fb type
      + core-fucosylated sialylated biantennary (fucosylated haptoglobin / AFP-L3 style)
      - agalactosylated / bisected core-fucosylated (IgG/IgA-derived, the GlycoCirrhoTest
        NGA2F type) which rise with cirrhosis severity and portal hypertension
      small + high-mannose (reported up in HCC)
    """
    H, N, F, S = _parse(name)
    w = 0.0
    if N == 2:                                   # oligomannose Man4..Man9
        w = 0.15 if H >= 5 else 0.0
    elif N == 3:                                 # hybrid / truncated
        if H >= 5 and S >= 1:
            w = 0.1 + 0.2 * (F >= 1)
        else:
            w = 0.0
    elif H == 3 and N >= 4:                      # agalactosylated (G0, G0F, G0FB)
        w = -0.5 - 0.4 * (F >= 1) - 0.2 * (N >= 5)
    elif H == 4 and N >= 4:                      # monogalactosylated, mostly IgG-type
        if S == 0:
            w = -0.4 - 0.2 * (F >= 1) - 0.1 * (N >= 5)
        else:
            w = -0.2 - 0.1 * (N >= 5)
    elif N == 4 and H == 5:                      # galactosylated biantennary
        if F >= 2:
            w = 1.0
        elif F == 1 and S >= 1:
            w = 0.45
        elif F == 1:
            w = -0.15                            # G2F, IgG
        elif S == 2:
            w = -0.25                            # main A2G2S2 of normal liver proteins
        else:
            w = -0.1
    elif N == 4 and H >= 6:                      # hybrid-like extra hexose
        w = 0.0
    elif N == 5 and H == 5:                      # bisected galactosylated biantennary
        w = -0.4 if F >= 1 else -0.25
        if S >= 1:
            w += 0.1
    elif N == 5 and H >= 6:                      # triantennary
        w = 0.35 + 0.1 * min(S, 3)
        if F >= 1:
            w += 0.45
        if F >= 2:
            w += 0.5
        if S == 0:
            w = 0.1
    elif N == 6 and H == 6:                      # incompletely galactosylated tetra / bisected tri
        w = 0.2
    elif N == 6 and H >= 7:                      # tetraantennary
        w = 0.3 + 0.1 * min(S, 4)
        if F >= 1:
            w += 0.35
    return w


def build(features, classes):
    w = np.array([glycan_weight(f) for f in features], dtype=float)
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, len(features)))
    W0[ci['hcc']] = w / 2.0
    W0[ci['lc']] = -w / 2.0
    # Inputs are centred near 0; shift so roughly the training HCC share (~73%) scores > 0.
    shift = 0.6 * np.linalg.norm(w)
    b = np.zeros(2)
    b[ci['hcc']] = shift / 2.0
    b[ci['lc']] = -shift / 2.0
    return {'W0': W0, 'b': b}
