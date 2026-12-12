"""Hand-written exon-definition model for MFASS strong-loss prediction.

f(x) = acceptor strength (best 3' splice site in the window where the real acceptor can be)
     + donor strength    (best 5' splice site in the window where the real donor can be)
     + small exonic-enhancer / silencer terms over the central (mostly exonic) region.

Prediction = f(natural) - f(variant): a variant that destroys the AG/GT, weakens the
polypyrimidine tract, the -3/+1 acceptor positions, the -1 / +3..+6 donor positions, removes a
purine-rich enhancer or creates a silencer gets a positive score.
"""
import numpy as np

A, C, G, T = 0, 1, 2, 3
BG = 0.25
FLOOR = -3.5     # most negative log-odds for a non-canonical position
KILL = -25.0     # a missing canonical dinucleotide base


def _lo(freqs, scale=1.0):
    """log2(p / 0.25) for the letters A, C, G, T, floored, times scale."""
    p = np.asarray(freqs, dtype=float)
    p = p / p.sum()
    return scale * np.maximum(np.log2(np.maximum(p, 1e-6) / BG), FLOOR)


def _donor():
    """9-mer donor: exon -3..-1, intron +1..+6 (consensus MAG|GTRAGT)."""
    rows = [
        _lo([0.33, 0.37, 0.18, 0.12], 0.8),   # -3
        _lo([0.61, 0.11, 0.12, 0.16], 0.8),   # -2
        _lo([0.10, 0.03, 0.80, 0.07], 0.8),   # -1  (last exon base, G)
        np.array([KILL, KILL, 2.0, KILL]),    # +1  G
        np.array([KILL, -3.0, KILL, 2.0]),    # +2  T (minor GC donor allowed, weaker)
        _lo([0.60, 0.03, 0.34, 0.03], 0.8),   # +3  R
        _lo([0.71, 0.08, 0.11, 0.10], 0.8),   # +4  A
        _lo([0.06, 0.05, 0.80, 0.09], 0.9),   # +5  G
        _lo([0.16, 0.16, 0.19, 0.49], 0.6),   # +6  T
    ]
    return np.array(rows)


def _acceptor():
    """23-mer acceptor: intron -20..-3, AG, exon +1..+3."""
    rows = []
    for pos in range(-20, -2):
        if pos <= -15:
            fr, sc = [0.16, 0.28, 0.18, 0.38], 0.6
        elif pos <= -5:
            fr, sc = [0.09, 0.33, 0.12, 0.46], 0.7
        elif pos == -4:
            fr, sc = [0.24, 0.30, 0.18, 0.28], 0.6
        else:  # -3
            fr, sc = [0.07, 0.62, 0.03, 0.28], 0.8
        rows.append(_lo(fr, sc))
    rows.append(np.array([2.0, KILL, KILL, KILL]))   # -2 A
    rows.append(np.array([KILL, KILL, 2.0, KILL]))   # -1 G
    rows.append(_lo([0.25, 0.13, 0.50, 0.12], 0.8))  # +1 G
    rows.append(_lo([0.26, 0.20, 0.17, 0.37], 0.3))  # +2
    rows.append(_lo([0.25, 0.25, 0.25, 0.25], 0.3))  # +3
    return np.array(rows)


def _motif(seq):
    idx = {'A': A, 'C': C, 'G': G, 'T': T}
    w = -np.ones((len(seq), 4))
    for i, ch in enumerate(seq):
        w[i, idx[ch]] = 1.0
    return w, -(len(seq) - 1.0)   # activation 1 on an exact match, 0 otherwise


# exonic region read by the enhancer / silencer terms: positions 81..99 are always exon,
# 50..125 are exon in most constructs.
EX_START, EX_END = 50, 126

# per-occurrence value of exonic motifs (positive = enhancer, negative = silencer)
MOTIFS = [
    ("GAA", 0.6),     # SR-protein (SRSF1/Tra2) purine-rich enhancer core
    ("GGA", 0.3),
    ("AAG", 0.3),
    ("ACAA", 0.2),
    ("TAG", -0.6),    # hnRNP A1 UAG(G)
    ("TAGG", -0.3),
    ("GGG", -0.3),    # hnRNP H/F in exons
    ("CTCT", -0.3),   # PTB
    ("TTTT", -0.2),
    ("GTAAG", -0.5),  # exonic decoy 5' splice site
    ("GTGAG", -0.4),
]

# per-base composition value inside the exon (purines / A favour inclusion)
COMP = {A: 0.25, C: -0.15, G: 0.10, T: -0.20}


def build(features, classes):
    filters, V = [], []

    # donor: G of GT lies at 100..141  -> filter start t = Gpos - 3
    filters.append(dict(weight=_donor(), bias=0.0, pool="max", start=97 - 2, end=139 + 2))
    V.append(1.0)

    # acceptor: A of AG lies at 39..79  -> filter start t = Apos - 18
    filters.append(dict(weight=_acceptor(), bias=0.0, pool="max", start=21 - 2, end=62 + 2))
    V.append(1.0)

    n = EX_END - EX_START
    # base composition (kept linear by a positive bias)
    w = np.zeros((1, 4))
    for k, v in COMP.items():
        w[0, k] = v
    filters.append(dict(weight=w, bias=1.0, pool="mean", start=EX_START, end=EX_END))
    V.append(float(n))

    for seq, val in MOTIFS:
        w, b = _motif(seq)
        L = len(seq)
        filters.append(dict(weight=w, bias=b, pool="mean", start=EX_START, end=EX_END - L + 1))
        V.append(val * (EX_END - L + 1 - EX_START))

    for f in filters:
        f["weight"] = np.asarray(f["weight"], dtype=float)
        f["bias"] = float(f["bias"])
    return dict(filters=filters, V=np.array([V], dtype=float), b=np.zeros(1))
