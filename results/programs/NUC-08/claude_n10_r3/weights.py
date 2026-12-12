import numpy as np

L = 1000
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}

# Alu consensus (AluY-like, forward orientation)
ALU = ("GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACGAGGTC"
       "AGGAGATCGAGACCATCCCGGCTAAAACGGTGAAACCCCGTCTCTACTAAAAATACAAAAAATTAGCCGG"
       "GCGTGGTGGCGGGCGCCTGTAGTCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATGGCGTGAACCCGGGA"
       "GGCGGAGCTTGCAGTGAGCCGAGATCGCGCCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCT"
       "CAAAAAAA")

# Active feature groups. "cpg", "l1" and "atract" are kept for reference only:
# on dev they did not help (see FINAL.md), so they are switched off.
FEATURES = ["gc", "alu", "splice"]
CPG_COEF = -30.0
# 3' end of the L1 (LINE-1) consensus, ORF2 end + 3' UTR
L1_3END = ("TGGGGACTGTGGTGGGGTCGGGGGAGGGGGGAGGGATAGCATTGGGAGATATACCTAATGCTAGATGAC"
           "ACATTAGTGGGTGCAGCGCACCAGCATGGCACATGTATACATATGTAACTAACCTGCACAATGTGCAC"
           "ATGTACCCTAAAACTTAGAGTAT")
L1_COEF = 15.0
ALU_COEF = 3.0
ATRACT_COEF = 50.0

# 5' splice site, exon -3..-1 | intron +1..+6  (columns A, C, G, T)
SS5 = [[0.3, 0.3, -0.3, -0.6],
       [1.0, -1.0, -1.0, -1.0],
       [-1.5, -1.5, 1.5, -1.5],
       [-3.0, -3.0, 2.0, -3.0],
       [-3.0, -3.0, -3.0, 2.0],
       [1.0, -2.0, 0.5, -2.0],
       [1.2, -1.0, -1.0, -1.0],
       [-1.5, -1.5, 1.5, -1.5],
       [-0.5, -0.5, -0.5, 0.7]]
SS5_THR = 8.0
# 3' splice site: polypyrimidine tract (11), N, Y A G | G
_Y = [-0.7, 0.5, -0.7, 0.5]
SS3 = [_Y] * 11 + [[0, 0, 0, 0],
                    [-2.0, 1.0, -2.0, 0.5],
                    [2.0, -3.0, -3.0, -3.0],
                    [-3.0, -3.0, 2.0, -3.0],
                    [0.0, -0.3, 0.5, -0.3]]
SS3_THR = 8.0
SPLICE_COEF = 100.0
SPLICE_BASE = 0.13


def rc(s):
    return "".join(COMP[c] for c in reversed(s))


def full(w, weight, bias, pool="mean"):
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias),
            "pool": pool, "start": 0, "end": L + 1 - w}


def kmer_filter(seq, mism, pool="max"):
    w = len(seq)
    W = np.zeros((w, 4))
    for j, c in enumerate(seq):
        W[j, IDX[c]] = 1.0
    # fires (>=1) when at most `mism` mismatches
    return full(w, W, -(w - mism - 1), pool)


def build(features, classes):
    filters, coefs = [], []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    base = 0.0
    if "gc" in FEATURES:
        add(full(1, [[0, 1, 1, 0]], 0.0), 10.0)   # GC fraction
        base -= 10.0 * 0.43
    if "cpg" in FEATURES:
        add(full(2, [[0, 1, 0, 0], [0, 0, 1, 0]], -1.0), CPG_COEF)  # CpG per bp
        base -= CPG_COEF * 0.012
    if "alu" in FEATURES:
        # several Alu 24-mers, both strands; mean pool = local Alu content
        n = 0
        for s0 in range(0, len(ALU) - 30, 24):
            k = ALU[s0:s0 + 24]
            for seq in (k, rc(k)):
                add(kmer_filter(seq, 6, "mean"), 1.0)
                n += 1
        # rescale coefficients
        for i in range(len(coefs) - n, len(coefs)):
            coefs[i] = ALU_COEF

    if "splice" in FEATURES:
        for W, thr in ((SS5, SS5_THR), (SS3, SS3_THR)):
            W = np.array(W, dtype=float)
            for M in (W, W[::-1, ::-1]):   # forward and reverse complement
                add(full(M.shape[0], M, -thr, "mean"), SPLICE_COEF)
        base -= SPLICE_BASE

    if "atract" in FEATURES:
        for seq in ("AAAAAAAA", "TTTTTTTT"):
            add(kmer_filter(seq, 0, "mean"), ATRACT_COEF)
        base -= ATRACT_COEF * 0.002

    if "l1" in FEATURES:
        for s0 in range(0, len(L1_3END) - 23, 24):
            k = L1_3END[s0:s0 + 24]
            for seq in (k, rc(k)):
                add(kmer_filter(seq, 6, "mean"), L1_COEF)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    b = np.array([0.0, base])
    return {"filters": filters, "V": V, "b": b}
