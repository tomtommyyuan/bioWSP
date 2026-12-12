import numpy as np

# CTCF core motif, position frequency counts written from memory of JASPAR MA0139.1
# (19 positions, consensus TGGCCACCAGGGGGCGCTA; core CCAsyAGrkGGCGC at positions 4-17).
# Rows: A, C, G, T.
CTCF_PFM = np.array([
    [87, 167, 281, 56, 8, 744, 40, 107, 851, 5, 333, 54, 12, 56, 104, 372, 82, 117, 402],
    [291, 145, 49, 800, 903, 13, 528, 433, 11, 0, 3, 12, 0, 8, 733, 13, 482, 322, 181],
    [76, 414, 449, 21, 0, 65, 334, 48, 32, 903, 566, 504, 890, 775, 5, 507, 307, 73, 266],
    [459, 187, 134, 36, 2, 91, 11, 324, 18, 3, 9, 341, 8, 71, 67, 17, 37, 396, 59],
], dtype=float)
BASES = "ACGT"

# Alignments of the 19-bp PWM against the window. The HOCOMOCO 20-bp model's orientation and its exact
# register relative to JASPAR are not known for sure, so several are scanned, each in its own hidden unit;
# relu(score - T) with a high T acts like a soft max: only the alignment that matches fires strongly.
SHIFTS = (-2, -1, 0, 1, 2, 3)  # JASPAR position p (1-based) sits at 20-mer position p + s
THRESH_BITS = 5.0             # unit threshold, bits above uniform background (p<1e-4 cut is ~8.4 bits)
BITS_WEIGHT = 0.20            # logit per bit of motif score above threshold

W_DNASE = {
    "dnase_motif": 1.2,
    "dnase_100bp": 0.8,
    "dnase_1kb": 0.3,
    "dnase_peak": 1.5,
    "dnase_peak_distance": -0.45,
}
BIAS = -1.5


def pwm_bits():
    p = (CTCF_PFM + 0.8) / (CTCF_PFM + 0.8).sum(axis=0, keepdims=True)
    return np.log2(p / 0.25)  # (4, 19)


def alignments():
    """Yield (name, {offset: row of 4 weights over A,C,G,T}) for every orientation and shift."""
    L = pwm_bits()
    n = L.shape[1]
    out = []
    for s in SHIFTS:
        # forward: JASPAR position p (1..19) at 20-mer position p+s, offset = p + s - 11
        fwd = {p + s - 11: L[:, p - 1] for p in range(1, n + 1)}
        out.append(("fwd%+d" % s, fwd))
        # reverse complement of the PWM read along the window
        rc = L[::-1, ::-1]  # complement rows (A<->T, C<->G) and reverse positions
        rev = {p + s - 11: rc[:, p - 1] for p in range(1, n + 1)}
        out.append(("rev%+d" % s, rev))
    return out


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    pos, neg = ci["occupied"], ci["not_occupied"]

    W0 = np.zeros((2, F))
    b = np.zeros(2)
    for f, w in W_DNASE.items():
        W0[pos, idx[f]] = w
    b[pos] = BIAS

    al = alignments()
    H = len(al)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (name, cols) in enumerate(al):
        for k, col in cols.items():
            for j, B in enumerate(BASES):
                W1[h, idx["pos_%d_%s" % (k, B)]] = col[j]
        b1[h] = -THRESH_BITS
        W2[pos, h] = BITS_WEIGHT
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
