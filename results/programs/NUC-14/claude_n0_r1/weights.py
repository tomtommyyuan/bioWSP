import numpy as np

# CTCF core motif, approximate counts of JASPAR MA0139.1 (19 bp), consensus
# TGGCCACCAGGGGGCGCTA (core CCAsyAGrkGGCrs at positions 4-17). Rows A, C, G, T.
CTCF_COUNTS = np.array([
    [87, 167, 281, 56, 8, 744, 40, 107, 851, 5, 333, 54, 12, 56, 104, 372, 82, 117, 402],
    [291, 145, 49, 800, 903, 13, 528, 433, 11, 0, 3, 12, 0, 8, 733, 13, 482, 322, 181],
    [76, 414, 449, 21, 0, 65, 334, 48, 32, 903, 566, 504, 890, 775, 5, 507, 307, 73, 266],
    [459, 187, 134, 36, 2, 91, 11, 324, 18, 3, 9, 341, 8, 71, 67, 17, 37, 396, 59],
], dtype=float)

BASES = "ACGT"
BACKGROUND = np.array([0.295, 0.205, 0.205, 0.295])

# The orientation and exact register of the HOCOMOCO 20-bp model relative to
# JASPAR is not known for sure, so one hidden unit per (orientation, shift):
# relu(PWM score - threshold). Only the true register exceeds the threshold
# for real CTCF matches, so the sum acts as a soft max = motif strength.
SHIFTS = [-3, -2, -1, 0, 1, 2, 3]
THRESH_BITS = 5.0     # threshold for the 19-bp log-odds (bits); see FINAL.md
W_MOTIF = 0.20       # log-odds per bit of motif score above the threshold


def pwm_logodds():
    freqs = (CTCF_COUNTS + 2.0) / (CTCF_COUNTS + 2.0).sum(axis=0, keepdims=True)
    return np.log2(freqs / BACKGROUND[:, None])  # (4, 19)


def motif_units(idx):
    """Return list of (vector over 409, bias offset) for each orientation/shift."""
    lo = pwm_logodds()
    rc = lo[::-1, ::-1]  # reverse complement: A<->T, C<->G, reversed positions
    units = []
    for mat in (lo, rc):
        for s in SHIFTS:
            w = np.zeros(len(idx))
            for p in range(19):
                off = p - 10 + s  # JASPAR pos 1 at offset -10 (+shift)
                for bi, B in enumerate(BASES):
                    w[idx[f"pos_{off}_{B}"]] = mat[bi, p]
            units.append(w)
    return units


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    c_occ = classes.index("occupied")

    W0 = np.zeros((2, F))
    b = np.zeros(2)

    # Chromatin accessibility: the dominant determinant of CTCF occupancy.
    lin = {
        "dnase_peak": 1.5,
        "dnase_motif": 0.8,
        "dnase_100bp": 0.8,
        "dnase_1kb": 0.3,
        "dnase_peak_distance": -0.5,
    }
    for f, v in lin.items():
        W0[c_occ, idx[f]] = v
    b[c_occ] = -1.5

    units = motif_units(idx)
    H = len(units)
    W1 = np.stack(units)
    b1 = np.full(H, -THRESH_BITS)
    W2 = np.zeros((2, H))
    W2[c_occ, :] = W_MOTIF

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
