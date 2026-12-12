"""Hand-written splice-strength model for MFASS strong-loss prediction.

f(x) = saturating score of the 3' splice site + saturating score of the 5' splice site
       + branch point + exonic composition / SRE motifs - decoy-site creation penalties.
The prediction is f(natural) - f(variant). No weights are fitted; all come from
published consensus frequencies of human splice sites and qualitative SRE knowledge.
"""
import numpy as np

A, C, G, T = 0, 1, 2, 3
L = 170
NEG = -10.0  # effectively forbids a letter


def _row(a, c, g, t):
    return [a, c, g, t]


def _lo(freqs):
    """log2 odds vs uniform background."""
    f = np.asarray(freqs, float)
    f = f / f.sum()
    return list(np.log2(f / 0.25))


# ---------------------------------------------------------------- 5' splice site
def donor_pwm():
    """Width 32: exon -20..-1 (idx 0..19), intron +1..+12 (idx 20..31)."""
    w = np.zeros((32, 4))
    # exonic composition far from the junction (purine-rich exons are better included,
    # U-rich / C-rich ones less; small weights)
    comp_exon = _row(0.12, -0.05, 0.08, -0.15)
    for i in range(0, 17):          # exon -20..-4
        w[i] = comp_exon
    w[17] = _lo([0.33, 0.36, 0.18, 0.13])   # -3
    w[18] = _lo([0.60, 0.13, 0.14, 0.13])   # -2
    w[19] = _lo([0.09, 0.04, 0.80, 0.07])   # -1
    w[20] = _row(NEG, NEG, 1.0, NEG)        # +1 G
    w[21] = _row(NEG, -1.5, NEG, 1.0)       # +2 T (minor GC donor allowed)
    w[22] = _lo([0.59, 0.03, 0.35, 0.03])   # +3
    w[23] = _lo([0.70, 0.08, 0.12, 0.10])   # +4
    w[24] = _lo([0.06, 0.05, 0.80, 0.09])   # +5
    w[25] = _lo([0.15, 0.15, 0.19, 0.51])   # +6
    # intron +7..+12: G-runs and U-rich stretches downstream of the donor enhance
    comp_int = _row(-0.08, -0.08, 0.15, 0.08)
    for i in range(26, 32):
        w[i] = comp_int
    return w


# ---------------------------------------------------------------- 3' splice site
def acceptor_pwm():
    """Width 32: intron -25..-1 (idx 0..24), exon +1..+7 (idx 25..31)."""
    w = np.zeros((32, 4))
    ppt_scale = 0.6
    for pos in range(-25, -4):      # -25..-5
        i = pos + 25
        if pos <= -21:
            fr = [0.17, 0.28, 0.17, 0.38]
        elif pos <= -15:
            fr = [0.12, 0.30, 0.13, 0.45]
        else:
            fr = [0.08, 0.33, 0.10, 0.49]
        w[i] = [ppt_scale * v for v in _lo(fr)]
    w[21] = _lo([0.20, 0.30, 0.20, 0.30])   # -4
    w[22] = _lo([0.05, 0.65, 0.02, 0.28])   # -3
    w[23] = _row(1.0, NEG, NEG, NEG)        # -2 A
    w[24] = _row(NEG, NEG, 1.0, NEG)        # -1 G
    w[25] = _lo([0.25, 0.13, 0.50, 0.12])   # +1
    comp_exon = _row(0.12, -0.05, 0.08, -0.15)
    for i in range(26, 32):                 # exon +2..+7
        w[i] = comp_exon
    return w


def kmer(seq, match=1.0, mismatch=-4.0):
    """Exact (IUPAC) k-mer detector: activation 1 on a match, 0 otherwise (bias = 1 - k)."""
    iupac = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'R': 'AG', 'Y': 'CT', 'N': 'ACGT',
             'W': 'AT', 'S': 'CG'}
    w = np.full((len(seq), 4), mismatch)
    for i, ch in enumerate(seq):
        for b in iupac[ch]:
            w[i, 'ACGT'.index(b)] = match
    return w, 1.0 - len(seq)


def build(features, classes):
    filters = []
    V = []

    def add(weight, bias, start, end, pool, v):
        weight = np.asarray(weight, float)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        # mean pooling: scale V by the window length so v is "per occurrence"
        V.append(v * (end - start) if pool == 'mean' else v)

    # Saturating response g(s) = relu(s-2) - 0.5 relu(s-7) - 0.5 relu(s-10):
    # slope 1 between 2 and 7, 0.5 up to 10, flat above (strong sites tolerate hits).
    sat = [(2.0, 1.0), (7.0, -0.5), (10.0, -0.5)]

    # 3' splice site: AG at first-2, first-1; first in [41, 81] -> t = first-25 in [16, 56]
    acc = acceptor_pwm()
    # max pooling: the best-scoring site in the window is the real one in nearly every
    # construct, and decoy sites elsewhere in the window then do not move the score.
    for thr, v in sat:
        add(acc, -thr, 16, 57, 'max', v)

    # 5' splice site: GT at last+1; last in [99, 140] -> t = last-19 in [80, 121]
    don = donor_pwm()
    for thr, v in sat:
        add(don, -thr, 80, 122, 'max', v)

    # Second, decoy-insensitive read-out of both sites: mean pooling (i.e. a sum over
    # positions) of a high-threshold, capped copy. Only good sites pass the threshold,
    # so breaking the real site costs its full value even if a decent cryptic site
    # elsewhere would keep the max-pooled score up.
    for pwm, s0, e0 in ((acc, 16, 57), (don, 80, 122)):
        add(pwm, -4.0, s0, e0, 'mean', 0.6)
        add(pwm, -8.0, s0, e0, 'mean', -0.6)

    # Branch point yTnAy upstream of the acceptor (BP ~18-40 nt upstream of the AG)
    bp = np.array([_row(-0.5, 0.5, -0.5, 0.5),
                   _row(-2.0, -1.0, -2.0, 1.5),
                   _row(0.0, 0.0, 0.0, 0.0),
                   _row(2.0, -3.0, -3.0, -3.0),
                   _row(-0.5, 0.5, -0.5, 0.5)])
    add(bp, -3.0, 0, 64, 'mean', 0.5)

    # New AG dinucleotides in the 3'ss region (AG exclusion zone / competing acceptors)
    w, b = kmer('AG')
    add(w, b, 15, 80, 'mean', -0.6)

    # New strong GT donor-like motifs anywhere around the exon (cryptic donors)
    w, b = kmer('GTRAG')
    add(w, b, 41, 150, 'mean', -0.6)

    # Exonic splicing regulators, counted in the region that is almost always exonic
    sre = [('GAAGA', 0.4), ('GGAGA', 0.25), ('AAGAA', 0.25),     # SR / Tra2 GAA-rich ESEs
           ('TAGG', -0.5), ('TAGT', -0.25), ('GGGG', -0.3),     # hnRNP A1 / H silencers
           ('TTTT', -0.2), ('CCCC', -0.2)]
    for s, v in sre:
        w, b = kmer(s)
        add(w, b, 70, 116, 'mean', v)

    # Exonic base composition in the exon core
    comp = np.array([_row(0.12, -0.05, 0.08, -0.15)])
    add(comp, 1.0, 70, 116, 'mean', 1.0)  # bias keeps it positive -> linear

    return dict(filters=filters, V=np.array([V], float), b=np.zeros(1))
