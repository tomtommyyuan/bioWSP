"""Hand-written H3K36me3 (K562) window detector. No training: every number is set by hand."""
import numpy as np

IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}

# Which hand-chosen features enter the score, and with what weight (per unit of the
# rough genome-wide standard deviation of that feature).
MODE = "final"


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def onehot_filter(seq, value=1.0):
    w = np.zeros((len(seq), 4))
    for j, c in enumerate(seq):
        w[j, IDX[c]] = value
    return w


def composition_filter(bases):
    """Width-1 filter that is 1 on any base in `bases` (mean pool -> fraction)."""
    w = np.zeros((1, 4))
    for c in bases:
        w[0, IDX[c]] = 1.0
    return w


def kmer_exact(seq):
    """Fires 1 exactly where seq occurs (weight 1 per base, bias -(L-1))."""
    return onehot_filter(seq), -(len(seq) - 1.0)


def kmer_fuzzy(seq, identity=0.75):
    """relu(matches - identity*L), scaled so a perfect match gives 1."""
    L = len(seq)
    thr = np.floor(identity * L)
    scale = 1.0 / (L - thr)
    return onehot_filter(seq, scale), -thr * scale


# Pieces of the Alu (AluS/AluY) consensus, chosen mostly free of CpG (CpGs decay fast in old copies).
ALU_PIECES = [
    "CCTGTAATCCCAGCACTTTGGGAG",
    "TCCCAGCTACTCGGGAGGCTGAGG",
    "ACTGCACTCCAGCCTGGGCGACAGAG",
    "GAGGCAGGAGAATGGCGTGAACC",
    "TCTCTACTAAAAATACAAAAAATTAGCC",
]

# Pieces of the L1 (L1HS/L1PA) 3' end.
L1_PIECES = [
    "CATGTATACATATGTAACTAACCTGCAC",
    "ATTGTGCACATGTACCCTAAAACTTAAAG",
]

# Zinc-finger linker "H T G E K P Y K C" coding sequence.
ZNF_PIECES = [
    "CACACTGGAGAGAAACCCTACAAATGTGA",
]


def feature_blocks():
    """Each block: (name, list of filters, combine) -> one feature = sum of its filters' pooled values."""
    blocks = {}
    n = 1000
    # GC fraction of the window
    blocks["gc"] = [dict(weight=composition_filter("GC"), bias=0.0, pool="mean", start=0, end=n)]
    # CpG dinucleotide frequency
    w, b = kmer_exact("CG")
    blocks["cpg"] = [dict(weight=w, bias=b, pool="mean", start=0, end=n - 1)]
    # Alu presence (both strands), max-pooled fuzzy matches
    alu = []
    for s in ALU_PIECES:
        for t in (s, revcomp(s)):
            w, b = kmer_fuzzy(t, 0.75)
            alu.append(dict(weight=w, bias=b, pool="max", start=0, end=n + 1 - len(t)))
    blocks["alu"] = alu
    # L1 3'-end pieces (the part that survives 5' truncation), both strands
    l1 = []
    for s in L1_PIECES:
        for t in (s, revcomp(s)):
            w, b = kmer_fuzzy(t, 0.75)
            l1.append(dict(weight=w, bias=b, pool="max", start=0, end=n + 1 - len(t)))
    blocks["l1"] = l1
    # AT-rich patches: share of 32-bp stretches with >= 24 A/T (L1s, LADs, gene deserts)
    w = np.zeros((32, 4))
    w[:, IDX["A"]] = w[:, IDX["T"]] = 1.0
    blocks["atpatch"] = [dict(weight=w / 8.0, bias=-23.0 / 8.0, pool="mean", start=0, end=n - 31)]
    # very GC-rich patches (CpG-island-like): >= 26 G/C in 32 bp
    w = np.zeros((32, 4))
    w[:, IDX["C"]] = w[:, IDX["G"]] = 1.0
    blocks["gcpatch"] = [dict(weight=w / 6.0, bias=-25.0 / 6.0, pool="mean", start=0, end=n - 31)]
    # excess local GC above 20/32 (62.5%), in GC-fraction units: subtracting it from "gc"
    # flattens the score for CpG-island-like / very GC-rich windows
    blocks["gchigh"] = [dict(weight=w / 32.0, bias=-20.0 / 32.0, pool="mean", start=0, end=n - 31)]
    # C2H2 zinc-finger linker (TGEKPYKC) as encoded in KRAB-ZNF 3' exons, which carry H3K36me3
    znf = []
    for s in ZNF_PIECES:
        for t in (s, revcomp(s)):
            w2, b2 = kmer_fuzzy(t, 0.75)
            znf.append(dict(weight=w2, bias=b2, pool="max", start=0, end=n + 1 - len(t)))
    blocks["znf"] = znf
    return blocks


# (centre, scale) per feature: rough genome-wide mean and spread of the pooled value,
# and the sign/weight of its contribution.
FEATURE_STATS = {
    "gc": (0.41, 0.06),
    "cpg": (0.010, 0.008),
    "alu": (0.5, 1.5),   # summed over 10 filters
    "l1": (0.3, 1.0),    # summed over 4 filters
    "atpatch": (0.05, 0.05),
    "gcpatch": (0.01, 0.02),
    "gchigh": (0.0, 0.06),   # same units/scale as gc
    "znf": (0.0, 0.33),
}

MODES = {
    "gc": {"gc": 1.0},
    "cpg": {"cpg": 1.0},
    "alu": {"alu": 1.0},
    "combo1": {"gc": 1.0, "cpg": 0.7, "alu": 0.3},
    "combo2": {"gc": 1.0, "cpg": -0.5, "alu": 0.3},
    "combo3": {"gc": 1.0, "cpg": 0.3, "alu": 0.3, "l1": -0.3, "atpatch": -0.4},
    "hump1": {"gc": 1.0, "gchigh": -2.0},
    "hump_alu_znf": {"gc": 1.0, "gchigh": -2.0, "alu": 0.4, "znf": 1.0},
    "hump_noalu": {"gc": 1.0, "gchigh": -2.0, "alu": -0.4},
    "final": {"gc": 1.0, "gchigh": -2.0, "alu": 0.2},
}


def build(features, classes):
    weights = MODES[MODE]
    blocks = feature_blocks()
    filters, coefs = [], []
    offset = 0.0
    for name, wt in weights.items():
        centre, scale = FEATURE_STATS[name]
        for f in blocks[name]:
            filters.append(f)
            coefs.append(wt / scale)
        offset += wt * centre / scale
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    b = np.array([0.0, -offset])
    pos = list(classes).index("H3K36me3") if "H3K36me3" in classes else 1
    if pos == 0:
        V = V[::-1].copy()
        b = b[::-1].copy()
    out = []
    for f in filters:
        out.append({"weight": np.asarray(f["weight"], float), "bias": float(f["bias"]),
                    "pool": f["pool"], "start": int(f["start"]), "end": int(f["end"])})
    return {"filters": out, "V": V, "b": b}
