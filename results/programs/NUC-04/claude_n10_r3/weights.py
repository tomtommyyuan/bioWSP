import numpy as np

# Column order A, C, G, T.
_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}

# TATA-box position frequency matrix (after Bucher 1990, human/eukaryotic Pol II TATA box),
# written from memory as approximate base frequencies.  Core TATAWAWR flanked by a weak
# G/C preference on both sides.
_TATA_FREQ = [
    # A     C     G     T
    [0.10, 0.40, 0.35, 0.15],   # -1 flank (G/C rich)
    [0.04, 0.08, 0.03, 0.85],   # T
    [0.90, 0.02, 0.02, 0.06],   # A
    [0.04, 0.02, 0.02, 0.92],   # T
    [0.92, 0.02, 0.02, 0.04],   # A
    [0.60, 0.02, 0.03, 0.35],   # W (mostly A)
    [0.88, 0.02, 0.02, 0.08],   # A
    [0.55, 0.04, 0.06, 0.35],   # W
    [0.42, 0.10, 0.40, 0.08],   # R
    [0.20, 0.30, 0.35, 0.15],   # +1 flank (G/C)
    [0.20, 0.32, 0.33, 0.15],   # +2 flank (G/C)
]

# Initiator (Inr) consensus YYA(+1)NWYY, written as frequencies.
_INR_FREQ = [
    [0.10, 0.45, 0.10, 0.35],   # Y  (-2)
    [0.05, 0.60, 0.05, 0.30],   # Y  (-1)  (C most common)
    [0.75, 0.05, 0.15, 0.05],   # A  (+1)
    [0.25, 0.25, 0.30, 0.20],   # N  (+2)
    [0.40, 0.10, 0.10, 0.40],   # W  (+3)
    [0.10, 0.40, 0.10, 0.40],   # Y  (+4)
    [0.10, 0.40, 0.10, 0.40],   # Y  (+5)
]


def _logodds(freq, bg=0.25):
    f = np.asarray(freq, dtype=float)
    f = f / f.sum(axis=1, keepdims=True)
    return np.log2(f / bg)


def _revcomp(w):
    # reverse positions, complement bases: A<->T, C<->G  => reverse column order
    return w[::-1, ::-1].copy()


def build(features, classes):
    tata = _logodds(_TATA_FREQ)          # max score ~ 15.6 bits
    inr = _logodds(_INR_FREQ)

    filters = []
    V1 = []

    # Geometry: plus-strand promoter -> TSS at index 49, TATA (starting ~ -31) at ~ index 18;
    # 11-mer starts one base earlier (flank). Minus-strand -> TSS at index 10, reverse-complemented
    # TATA occupies ~ indices 34..41, so the 11-mer starts ~ index 32.
    # Forward: TATA 'T' at index start+1, i.e. relative position -(48-start); pool covers T at -34..-23.
    # Reverse: TATA 'T' at index start+9 = 10+k for position -k; pool covers k = 23..34.
    TATA_THR = 0.5
    W_TATA = 0.75
    # 1. forward TATA box, upstream of a plus-strand TSS
    filters.append({"weight": tata, "bias": -TATA_THR, "pool": "max", "start": 14, "end": 26})
    V1.append(W_TATA)
    # 2. reverse-complement TATA box, upstream of a minus-strand TSS
    filters.append({"weight": _revcomp(tata), "bias": -TATA_THR, "pool": "max", "start": 24, "end": 36})
    V1.append(W_TATA)

    # 3. Initiator at plus-strand TSS (A+1 at index 49 => 7-mer starts at 47)
    INR_THR = 2.0
    filters.append({"weight": inr, "bias": -INR_THR, "pool": "max", "start": 44, "end": 51})
    V1.append(0.25)
    # 4. Initiator at minus-strand TSS (T at index 10; rc 7-mer ends at index 12 => starts 6)
    filters.append({"weight": _revcomp(inr), "bias": -INR_THR, "pool": "max", "start": 3, "end": 10})
    V1.append(0.25)

    # 5. G+C content over the whole window (promoters are GC-richer than bulk genome, ~41% GC)
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    filters.append({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 300})
    V1.append(8.0)
    # 6. CpG dinucleotide density (CpG depleted in bulk genome, ~1%; enriched at promoters)
    cg = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    filters.append({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": 299})
    V1.append(60.0)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(V1)
    # centre: GC 0.41*8=3.3, CpG 0.01*60=0.6, background TATA/Inr ~ small
    b = np.array([0.0, -8.2])
    return {"filters": filters, "V": V, "b": b}
