import numpy as np

# Column order: A, C, G, T
A, C, G, T = 0, 1, 2, 3
L = 600

# Geometry. B = first exon base, expressed in "forward-equivalent" coordinates.
# Plus-strand acceptors: boundary at B_F (exon starts at window position 300).
# Minus-strand acceptors appear reverse-complemented; their forward-equivalent boundary
# B_R maps to plus positions via q -> 599 - q (so the exon occupies plus positions <= 300).
B_F = 300
B_R = 299


def place(w, off, strand):
    """Return (weight, start) for a forward-oriented filter `w` whose row 0 sits at
    position B + off of the acceptor; for the reverse strand the filter is
    reverse-complemented and positioned at the mirrored location."""
    n = len(w)
    if strand == "+":
        return w.copy(), B_F + off
    tf = B_R + off
    return w[::-1, ::-1].copy(), L - n - tf


def acceptor_pwm():
    """Log-odds (log2 vs uniform) PWM of the human 3' splice site, 32 columns:
    intron positions -28..-1 (rows 0..27) and exon +1..+4 (rows 28..31).
    Consensus: (Y)n N C A G | G"""
    W = np.zeros((32, 4))
    for j in range(32):
        pos = j - 28 if j < 28 else j - 27
        if -28 <= pos <= -21:  # distal pyrimidine-rich region / branch-point area
            W[j] = [-0.4, 0.25, -0.35, 0.35]
        elif -20 <= pos <= -5:  # polypyrimidine tract (strongest -15..-5)
            s = 1.0 if pos >= -15 else 0.75
            W[j] = [-1.5 * s, 0.5 * s, -1.4 * s, 0.85 * s]
        elif pos == -4:
            W[j] = [0.0, 0.3, -0.7, 0.1]
        elif pos == -3:  # C (~70%) / T (~25%)
            W[j] = [-2.5, 1.5, -4.0, 0.0]
        elif pos == -2:  # invariant A
            W[j] = [2.0, -6.0, -6.0, -6.0]
        elif pos == -1:  # invariant G
            W[j] = [-6.0, -6.0, 2.0, -6.0]
        elif pos == 1:  # exon +1, G preferred (~50%), A next
            W[j] = [0.0, -0.8, 1.0, -0.9]
        # +2..+4 left neutral
    return W


def exon_filter():
    """Gated exon-content filter: rows 0,1 = intron -2,-1 (AG anchor, hard penalty if absent),
    rows 2..31 = exon +1..+30.  Exons are GC/purine richer and T-poorer than introns."""
    W = np.zeros((32, 4))
    W[0] = [0.0, -10.0, -10.0, -10.0]
    W[1] = [-10.0, -10.0, 0.0, -10.0]
    for j in range(3, 32):  # +2..+30
        W[j] = [0.05, 0.1, 0.25, -0.3]
    return W


def build(features, classes):
    filters = []
    V1 = []

    # 1-2: core acceptor PWM on each strand, thresholded (relu acts as a soft max over strands)
    thr = 0.0
    for s in "+-":
        w, st = place(acceptor_pwm(), -28, s)
        filters.append({"weight": w, "bias": -thr, "pool": "max", "start": st, "end": st + 1})
        V1.append(1.0)

    # AG exclusion zone. AG dinucleotides are depleted between the branch point and the
    # acceptor AG (the acceptor is the first AG downstream of the branch point).
    # One small filter per position k (AG at k,k+1), gated by the acceptor AG at -2,-1 on the
    # same strand: it outputs 1 only if all four bases match, so the penalty applies only to
    # the strand that actually carries the candidate acceptor.
    for k in range(-22, -3):  # k+1 <= -3
        n = -k  # rows k..-1
        w = np.zeros((n, 4))
        w[0, A] = 1.0
        w[1, G] = 1.0
        w[n - 2, A] = 1.0
        w[n - 1, G] = 1.0
        pen = 2.0 if k >= -12 else 1.0
        for s in "+-":
            ww, st = place(w, k, s)
            filters.append({"weight": ww, "bias": -3.0, "pool": "max", "start": st, "end": st + 1})
            V1.append(-pen)

    # 5-6: exon composition downstream of the boundary, gated by the AG on that strand
    for s in "+-":
        w, st = place(exon_filter(), -2, s)
        filters.append({"weight": w, "bias": 3.0, "pool": "max", "start": st, "end": st + 1})
        V1.append(0.5)

    # 7-8: upstream intron (-60..-29) is pyrimidine/T rich around the branch-point region.
    # Not gated (beyond the 32-bp reach of the AG anchor), so kept weak.
    up = np.tile(np.array([-0.2, 0.1, -0.3, 0.3]), (32, 1))
    for s in "+-":
        w, st = place(up, -60, s)
        filters.append({"weight": w, "bias": 10.0, "pool": "max", "start": st, "end": st + 1})
        V1.append(0.4)

    # (Tried: further-upstream intron and further-downstream exon composition; neutral on dev.)

    # 9-10: the exon that starts at the acceptor usually ends in a 5' splice site (donor)
    # 40-290 bp downstream: best donor match (CAG|GTRAGT, -3..+6) in that range, thresholded.
    donor = np.array([
        [0.5, 0.5, -0.4, -1.3],   # -3
        [1.3, -1.0, -1.0, -1.0],  # -2
        [-0.9, -1.6, 1.6, -1.6],  # -1
        [-6.0, -6.0, 2.0, -6.0],  # +1 G
        [-6.0, -6.0, -6.0, 2.0],  # +2 T
        [1.2, -2.5, 0.5, -2.5],   # +3 A/G
        [1.5, -1.3, -1.0, -1.3],  # +4 A
        [-1.3, -1.5, 1.6, -1.3],  # +5 G
        [-0.6, -0.5, -0.6, 1.0],  # +6 T
    ])
    d_lo, d_hi = 40, 290  # position of the donor G (+1) relative to B
    for s in "+-":
        w, st = place(donor, d_lo - 3, s)
        if s == "+":
            en = st + (d_hi - d_lo) + 1
        else:  # mirrored: start decreases as distance grows
            en = st + 1
            st = st - (d_hi - d_lo)
        filters.append({"weight": w, "bias": -7.0, "pool": "max", "start": st, "end": en})
        V1.append(0.3)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(V1)
    b = np.array([0.0, -3.0 - 3.0 * 0.5 - 2 * 10.0 * 0.4])
    return {"filters": filters, "V": V, "b": b}
