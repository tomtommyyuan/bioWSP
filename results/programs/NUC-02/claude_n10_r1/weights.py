import numpy as np

# Column order A, C, G, T
BG = np.array([0.29, 0.21, 0.21, 0.29])  # human genomic background composition


# Approximate human splice-acceptor position frequency matrix (from literature consensus,
# e.g. Shapiro & Senapathy 1987, Burge 1999, MaxEntScan), positions relative to the
# intron/exon boundary: -26 ... -1 are intronic (-2,-1 = AG), +1 ... +3 exonic.
def _acceptor_pfm():
    rows = []
    # -26 .. -21 : branch-point region / start of tract, mildly pyrimidine-rich
    for _ in range(6):
        rows.append([0.20, 0.27, 0.15, 0.38])
    # -20 .. -15 : polypyrimidine tract (moderate)
    for _ in range(6):
        rows.append([0.12, 0.31, 0.12, 0.45])
    # -14 .. -5 : polypyrimidine tract (strong), depleted of A and G (AG exclusion zone)
    for _ in range(10):
        rows.append([0.08, 0.36, 0.08, 0.48])
    rows.append([0.24, 0.34, 0.20, 0.22])      # -4  (N, slight C)
    rows.append([0.05, 0.70, 0.01, 0.24])      # -3  (Y, mostly C)
    rows.append([0.995, 0.001, 0.002, 0.002])  # -2  A
    rows.append([0.002, 0.001, 0.995, 0.002])  # -1  G
    rows.append([0.25, 0.14, 0.49, 0.12])      # +1  (G preferred)
    rows.append([0.24, 0.20, 0.20, 0.36])      # +2
    rows.append([0.24, 0.26, 0.26, 0.24])      # +3
    pfm = np.array(rows, dtype=float)
    return pfm / pfm.sum(1, keepdims=True)


# Window geometry (dev-confirmed): window index 300 holds the first exonic base of the
# acceptor in gene orientation, for genes on either strand.
#   plus strand : gene position p (p=-1 last intron base, p=+1 first exon base) -> index 300+p  (p<0)
#                                                                              -> index 299+p  (p>0)
#   minus strand: the window shows the reverse complement            -> index 300-p  (p<0)
#                                                                    -> index 301-p  (p>0)
def _idx(p, strand):
    if strand == 0:
        return 300 + p if p < 0 else 299 + p
    return 300 - p + 1 if p < 0 else 301 - p


def _block(pfm, p_first, p_last, bias, strand):
    """Filter scoring gene positions p_first..p_last (5'->3' in gene orientation)."""
    lo = np.clip(np.log(pfm / BG), -6.0, None)
    if strand == 0:
        w, t = lo, _idx(p_first, 0)
    else:
        w, t = lo[::-1, ::-1].copy(), _idx(p_last, 1)
    return {"weight": w, "bias": float(bias), "pool": "max", "start": int(t), "end": int(t + 1)}


def _const_pfm(freq, n):
    f = np.tile(np.array(freq, dtype=float), (n, 1))
    return f / f.sum(1, keepdims=True)


USE_FLANKS = False   # dev: flanks lowered AUROC 0.986 -> 0.965, so they are off
CORE_BIAS = 8.0      # dev AUROC: bias 5 -> 0.9856, 8 -> 0.9863, 12 -> 0.9827


def build(features, classes):
    core = _acceptor_pfm()                 # gene positions -26 .. +3
    filters, wts = [], []
    for s in (0, 1):
        filters.append(_block(core, -26, 3, CORE_BIAS, s)); wts.append(1.0)
    if USE_FLANKS:
        # upstream intron -58..-27: branch point region, mildly pyrimidine (T) rich
        up = _const_pfm([0.22, 0.25, 0.20, 0.33], 32)
        # downstream exon +4..+35: exonic, more G/C, fewer T
        ex = _const_pfm([0.26, 0.25, 0.27, 0.22], 32)
        for s in (0, 1):
            filters.append(_block(up, -58, -27, 12.0, s)); wts.append(1.0)
            filters.append(_block(ex, 4, 35, 12.0, s)); wts.append(1.0)

    K = len(filters)
    wts = np.array(wts)
    V = np.zeros((2, K))
    V[1] = 0.5 * wts
    V[0] = -0.5 * wts
    # remove the constant biases of the always-on flank filters, then centre
    const = sum(wts[i] * f["bias"] for i, f in enumerate(filters[2:], start=2))
    shift = 9.0 + (CORE_BIAS - 8.0) + const
    b = np.array([shift / 2, -shift / 2])
    return {"filters": filters, "V": V, "b": b}
