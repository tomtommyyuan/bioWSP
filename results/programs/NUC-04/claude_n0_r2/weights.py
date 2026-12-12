import numpy as np

# Column order A, C, G, T
BG = np.array([0.295, 0.205, 0.205, 0.295])  # human genome background composition

# Core TATA box (TATAWAWR), expressed as base probabilities per position, with one mild
# G/C-rich flank on each side (TATA boxes are typically flanked by GC-rich sequence).
TATA_PROBS = np.array([
    #  A     C     G     T
    [0.15, 0.33, 0.37, 0.15],  # -1 flank, G/C preferred
    [0.04, 0.08, 0.03, 0.85],  # T
    [0.90, 0.01, 0.01, 0.08],  # A
    [0.08, 0.01, 0.01, 0.90],  # T
    [0.70, 0.01, 0.01, 0.28],  # A (or T)
    [0.60, 0.02, 0.03, 0.35],  # W
    [0.85, 0.01, 0.04, 0.10],  # A
    [0.50, 0.05, 0.10, 0.35],  # W
    [0.40, 0.10, 0.40, 0.10],  # R
    [0.20, 0.30, 0.30, 0.20],  # +1 flank, mild G/C
])

# Initiator (YYANWYY), A = TSS (+1) at index 2
INR_PROBS = np.array([
    [0.10, 0.45, 0.10, 0.35],  # Y
    [0.05, 0.55, 0.05, 0.35],  # Y (C strongly preferred at -1)
    [0.70, 0.05, 0.20, 0.05],  # A(+1) (G also tolerated)
    [0.25, 0.25, 0.25, 0.25],  # N
    [0.35, 0.10, 0.20, 0.35],  # W
    [0.10, 0.40, 0.10, 0.40],  # Y
    [0.15, 0.35, 0.15, 0.35],  # Y
])

# Upstream TFIIB recognition element BREu (SSRCGCC), immediately 5' of the TATA box
BRE_PROBS = np.array([
    [0.10, 0.40, 0.40, 0.10],  # S
    [0.10, 0.40, 0.40, 0.10],  # S
    [0.40, 0.10, 0.40, 0.10],  # R
    [0.05, 0.80, 0.10, 0.05],  # C
    [0.05, 0.10, 0.80, 0.05],  # G
    [0.05, 0.80, 0.10, 0.05],  # C
    [0.05, 0.80, 0.10, 0.05],  # C
])


def log_odds(probs, floor=-2.5):
    lo = np.log(probs / BG[None, :])
    return np.maximum(lo, floor)


def revcomp(w):
    # reverse rows, complement columns (A<->T, C<->G): column order A,C,G,T -> T,G,C,A
    return w[::-1, ::-1].copy()


def build(features, classes):
    filters = []
    coefs = []

    TSS_PLUS = 49   # TSS position for a plus-strand promoter
    TSS_MINUS = 10  # TSS position for a minus-strand promoter (read reverse-complemented)

    # ---- TATA box, plus strand. The core T sits at about -31..-28; the matrix starts one base
    # before it (flank). Allow core T between -37 and -23 (EPD searches roughly -40..-20).
    tata = log_odds(TATA_PROBS)
    w = tata.shape[0]
    core_lo, core_hi = -37, -23
    filters.append({"weight": tata, "bias": -2.0, "pool": "max",
                    "start": TSS_PLUS + core_lo - 1, "end": TSS_PLUS + core_hi - 1 + 1})
    coefs.append(1.0)

    # ---- TATA box, minus strand: reverse complement. A plus-oriented element covering relative
    # coordinates [s, s+w-1] maps to forward positions TSS_MINUS - (s+w-1) .. TSS_MINUS - s.
    tata_rc = revcomp(tata)
    s_hi = core_hi - 1  # matrix start relative coordinate (flank)
    s_lo = core_lo - 1
    st = TSS_MINUS - (s_hi + w - 1)
    en = TSS_MINUS - (s_lo + w - 1) + 1
    filters.append({"weight": tata_rc, "bias": -2.0, "pool": "max", "start": st, "end": en})
    coefs.append(1.0)

    # ---- Initiator at TSS, plus strand: A(+1) at index 2, allow +/-4 bp
    inr = log_odds(INR_PROBS)
    wi = inr.shape[0]
    filters.append({"weight": inr, "bias": -2.5, "pool": "max",
                    "start": TSS_PLUS - 2 - 4, "end": TSS_PLUS - 2 + 4 + 1})
    coefs.append(0.5)
    # minus strand: A(+1) is at forward position TSS_MINUS, at RC index wi-1-2
    inr_rc = revcomp(inr)
    filters.append({"weight": inr_rc, "bias": -2.5, "pool": "max",
                    "start": TSS_MINUS - (wi - 1 - 2) - 4, "end": TSS_MINUS - (wi - 1 - 2) + 4 + 1})
    coefs.append(0.5)

    # ---- BREu just upstream of TATA (relative ~ -38..-32), weak contribution
    bre = log_odds(BRE_PROBS)
    wb = bre.shape[0]
    filters.append({"weight": bre, "bias": -2.5, "pool": "max",
                    "start": TSS_PLUS - 45, "end": TSS_PLUS - 34 + 1})
    coefs.append(0.3)
    bre_rc = revcomp(bre)
    filters.append({"weight": bre_rc, "bias": -2.5, "pool": "max",
                    "start": TSS_MINUS + 34 - (wb - 1), "end": TSS_MINUS + 45 - (wb - 1) + 1})
    coefs.append(0.3)

    # ---- GC content over the whole window (promoter-proximal DNA is GC-richer than the
    # genome average of ~41%), mean-pooled -> fraction G+C
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 300})
    coefs.append(20.0)

    # ---- CpG dinucleotide density (depleted genome-wide ~1%, enriched near promoters)
    cpg = np.array([[0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]])
    filters.append({"weight": cpg, "bias": -1.0, "pool": "mean", "start": 0, "end": 299})
    coefs.append(60.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    # centre: genome-like window (GC 0.41, CpG 0.01, no motifs) -> about -2.5;
    # expected TATA promoter (GC ~0.48, CpG ~0.03, TATA hit ~3-5) -> clearly positive
    offset = 20.0 * 0.45 + 60.0 * 0.018 + 1.5
    b = np.array([0.0, -offset])
    for f in filters:
        f["weight"] = np.asarray(f["weight"], dtype=float)
        f["bias"] = float(f["bias"])
        f["start"] = int(f["start"])
        f["end"] = int(f["end"])
    return {"filters": filters, "V": V, "b": b}
