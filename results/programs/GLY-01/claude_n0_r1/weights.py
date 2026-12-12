import re
import numpy as np


def _parse(name):
    """Return (Hex, HexNAc, dHex, NeuAc) counts from a composition name."""
    def get(tag):
        m = re.search(r'(?<![A-Za-z])' + tag + r'(?:\[[^\]]*\])?\((\d+)\)', name)
        return int(m.group(1)) if m else 0
    return get('Hex'), get('HexNAc'), get('dHex'), get('NeuAc')


def _weight(h, n, f, s):
    """Prior-knowledge weight: positive = more typical of HCC than of cirrhosis alone."""
    # Oligomannose (Man5-Man9): modestly raised in HCC serum (Man5/Man6 most reported).
    if n == 2:
        return 0.3 if h in (5, 6) else 0.15

    # Hybrid / truncated (HexNAc 3): small; fucosylated forms slightly towards HCC.
    if n == 3:
        if f >= 1 and s >= 1:
            return 0.3
        if f >= 1:
            return 0.1
        return 0.0

    galactosylated_full = h >= n + 1  # fully (or nearly) galactosylated complex glycan

    # Tri- / tetra-antennary complex glycans (HexNAc 5 / 6 with full galactosylation):
    # increased branching (GnT-V) and sialyl-Lewis-x type fucosylation in HCC
    # (GlycoHCCTest: NA3Fb up in HCC).
    if n >= 5 and galactosylated_full:
        w = 0.6
        if f >= 1:
            w += 0.4
        if f >= 2:
            w += 0.2
        if s == 0:
            w -= 0.3
        return w

    # Bisected / partly galactosylated tetra-HexNAc6 forms (e.g. Hex6HexNAc6): ambiguous,
    # contain triantennary branches; mildly towards HCC.
    if n == 6:
        return 0.3 if f >= 1 else 0.15

    # Biantennary fully galactosylated (Hex5HexNAc4) and Hex6HexNAc4.
    if n == 4 and h >= 5:
        if f >= 2:
            return 1.0  # antennary + core fucose (Lewis-type): HCC
        if f == 1 and s >= 1:
            return 0.15  # core-fucosylated sialylated (haptoglobin, AFP-L3-like)
        if f == 1:
            return -0.3  # G2F asialo: largely IgG
        if s >= 2:
            return -0.3  # main A2G2S2: relatively displaced by branching in HCC
        return 0.0

    # Agalactosylated / monogalactosylated and bisected forms (IgG-type):
    # raised by the hypergammaglobulinaemia and GnT-III of cirrhosis (GlycoCirrhoTest: NGA2FB).
    if not galactosylated_full:
        if f >= 1 and s == 0:
            w = -0.8
        elif f >= 1:
            w = -0.4
        elif s == 0:
            w = -0.4
        else:
            w = -0.2
        return w

    return 0.0


def build(features, classes):
    w = np.array([_weight(*_parse(f)) for f in features], dtype=float)
    # Centre the weights so the score is a contrast between glycan classes (inputs are
    # within-patient normalized, i.e. compositional), and scale to a moderate size.
    w = w - w.mean()
    w = w / np.abs(w).sum() * 6.0
    W0 = np.zeros((2, len(features)))
    i_hcc = classes.index('hcc')
    i_lc = classes.index('lc')
    W0[i_hcc] = w / 2
    W0[i_lc] = -w / 2
    b = np.zeros(2)
    # ~73% of patients are HCC: shift the threshold so most patients are called HCC.
    b[i_hcc] = 0.25
    b[i_lc] = -0.25
    return {'W0': W0, 'b': b}
