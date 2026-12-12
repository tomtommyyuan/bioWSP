import numpy as np

# Column order A, C, G, T
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = np.array([3, 2, 1, 0])  # A<->T, C<->G

# Window geometry (TASK.md): plus-strand promoters have TSS at index 49,
# minus-strand promoters have TSS at index 10 and read reverse-complemented.
TSS_PLUS = 49
TSS_MINUS = 10


def pwm(rows):
    """rows: list of dicts base->score; unspecified bases get the row's 'other' (default -1.5)."""
    m = np.zeros((len(rows), 4))
    for j, r in enumerate(rows):
        other = r.get("other", -1.5)
        for b in "ACGT":
            m[j, IDX[b]] = r.get(b, other)
    return m


def revcomp(m):
    return m[::-1][:, COMP].copy()


# TATA box, consensus TATAWAWR (Bucher 1990 style), log-odds-like scores.
TATA = pwm([
    {"T": 1.6, "C": -0.8},
    {"A": 1.6},
    {"T": 1.6},
    {"A": 1.5, "T": 0.6},
    {"A": 1.0, "T": 1.0},
    {"A": 1.3, "T": 0.4},
    {"A": 0.8, "T": 0.8, "G": -0.3},
    {"A": 0.5, "G": 0.5, "other": -0.4},
])
TATA_MAX = TATA.max(axis=1).sum()

# Initiator, consensus YYANWYY with A at +1 (offset 2).
INR = pwm([
    {"C": 0.6, "T": 0.6, "other": -0.6},
    {"C": 1.0, "T": 0.6, "other": -0.8},
    {"A": 1.5, "G": 0.2, "other": -1.2},
    {"A": 0.0, "C": 0.0, "G": 0.0, "T": 0.0},
    {"A": 0.6, "T": 0.8, "other": -0.5},
    {"C": 0.6, "T": 0.6, "other": -0.5},
    {"C": 0.6, "T": 0.6, "other": -0.5},
])
INR_OFF = 2

# Sp1 GC box GGGGCGGGG (core GGGCGG)
GCBOX = pwm([
    {"G": 1.0, "other": -1.0},
    {"G": 1.0, "other": -1.0},
    {"G": 1.0, "other": -1.0},
    {"C": 1.0, "other": -1.0},
    {"G": 1.0, "other": -1.0},
    {"G": 1.0, "other": -1.0},
])


SOFT_W = 0.0
# TATA first T distance upstream of TSS: k in [K_LO, K_HI]
K_LO, K_HI = 26, 33


def filt(weight, bias, pool, start, end):
    w = weight.shape[0]
    start = max(0, int(start))
    end = min(301 - w, int(end))
    return {"weight": np.asarray(weight, float), "bias": float(bias), "pool": pool,
            "start": start, "end": end}


def build(features, classes):
    filters = []
    coefs = []

    # --- TATA box, positional ---
    # EPD TATA motif: first T roughly at -35..-20 relative to TSS (typically ~-30).
    tata_bias = -(TATA_MAX - 5.5)  # fires for matches within ~5.5 units of consensus
    soft_bias = -(TATA_MAX - 6.0)  # weaker, graded version
    rc = revcomp(TATA)
    for bias, wt in [(tata_bias, 1.0), (soft_bias, SOFT_W)]:
        if wt == 0:
            continue
        # plus strand: motif starts at TSS-k
        filters.append(filt(TATA, bias, "max", TSS_PLUS - K_HI, TSS_PLUS - K_LO + 1))
        coefs.append(wt)
        # minus strand: forward-strand reverse-complement occupies TSS+k-7..TSS+k
        filters.append(filt(rc, bias, "max", TSS_MINUS + K_LO - 7, TSS_MINUS + K_HI - 7 + 1))
        coefs.append(wt)

    # --- Initiator at the TSS ---
    inr_max = INR.max(axis=1).sum()
    inr_bias = -(inr_max - 2.5)
    filters.append(filt(INR, inr_bias, "max", TSS_PLUS - INR_OFF - 3, TSS_PLUS - INR_OFF + 4))
    coefs.append(0.4)
    rci = revcomp(INR)
    off_rc = INR.shape[0] - 1 - INR_OFF
    filters.append(filt(rci, inr_bias, "max", TSS_MINUS - off_rc - 3, TSS_MINUS - off_rc + 4))
    coefs.append(0.4)

    # --- Background TATA-like density over the whole window (penalty for AT-rich junk) ---
    filters.append(filt(TATA, tata_bias, "mean", 0, 301))
    coefs.append(-3.0)
    filters.append(filt(rc, tata_bias, "mean", 0, 301))
    coefs.append(-3.0)

    # --- GC content near the core promoter (covers both orientations) ---
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append(filt(gc, 0.0, "mean", 0, 120))
    coefs.append(3.0)

    # --- CpG dinucleotides over whole window ---
    cg = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    filters.append(filt(cg, -1.0, "mean", 0, 301))
    coefs.append(25.0)

    # --- Sp1 GC boxes (either strand) ---
    filters.append(filt(GCBOX, -4.0, "max", 0, 301))
    coefs.append(0.3)
    filters.append(filt(revcomp(GCBOX), -4.0, "max", 0, 301))
    coefs.append(0.3)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # centre: rough expected background contribution
    b = np.array([0.0, -3.3])
    return {"filters": filters, "V": V, "b": b}
