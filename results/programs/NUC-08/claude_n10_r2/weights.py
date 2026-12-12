import numpy as np

BASES = "ACGT"
L = 1000

# Which hand-designed features to use and their output weights (score contribution).
# Each entry: name -> weight on the pooled feature.
USE = {"gc": 1.0, "alu": 0.0006, "cpg": 1.0, "znf": 0.03, "l1": -0.0012}
BIAS = -0.44


def onehot(seq):
    m = np.zeros((len(seq), 4))
    for i, ch in enumerate(seq):
        if ch in BASES:
            m[i, BASES.index(ch)] = 1.0
    return m


def revcomp(seq):
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
    return "".join(comp[c] for c in reversed(seq))


IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "W": "AT", "S": "CG",
         "K": "GT", "M": "AC", "H": "ACT", "N": "ACGT"}
COMP_IUPAC = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "W": "W", "S": "S",
              "K": "M", "M": "K", "H": "D", "N": "N"}


def iupac_filter(seq, mism):
    w = len(seq)
    m = np.zeros((w, 4))
    for i, ch in enumerate(seq):
        for b in IUPAC.get(ch, "ACGT" if ch == "D" else ""):
            m[i, BASES.index(b)] = 1.0
        if ch == "D":
            m[i] = [1, 0, 1, 1]
    return {"weight": m, "bias": float(-(w - mism - 1)), "pool": "max", "start": 0, "end": L - w + 1}


def iupac_rc(seq):
    return "".join(COMP_IUPAC.get(c, "N") if c != "D" else "H" for c in reversed(seq))


# C2H2 zinc-finger linker (H-T-G-E-K-P-Y-K-C): repeated in KZFP 3' exons, which carry H3K36me3
ZNF_LINKER = "CAYACWGGAGARAARCCHTAYAARTG"


def kmer_filter(seq, mism, pool="max"):
    """+1 per matching base; fires (value = matches - (w - mism)) when <= mism mismatches."""
    w = len(seq)
    return {"weight": onehot(seq), "bias": float(-(w - mism - 1)), "pool": pool,
            "start": 0, "end": L - w + 1}


def comp_filter(vec, pool="mean"):
    return {"weight": np.array([vec], dtype=float), "bias": 0.0, "pool": pool,
            "start": 0, "end": L}


# Alu consensus (AluY-like), well-conserved stretches
ALU_KMERS = [
    "TGTAATCCCAGCACTTTGGG",
    "GAGGTCAGGAGATCGAGACC",
    "GAGACCATCCCGGCTAAAAC",
    "GCCTGTAGTCCCAGCTACTC",
    "GGGAGGCTGAGGCAGGAGAA",
    "TGCACTCCAGCCTGGGCGAC",
    "GGCTCACGCCTGTAATCCCA",
    "AGGCGGAGCTTGCAGTGAGC",
]


# L1 (LINE-1) 3' region (end of ORF2 and 3' UTR); most genomic L1 copies are 5'-truncated,
# so the 3' end is the part most often present.
L1_KMERS = [
    "GGGAGATATACCTAATGCTA",
    "GATGACACATTAGTGGGTGC",
    "CACCAGCATGGCACATGTAT",
    "AACCTGCACAATGTGCACAT",
    "ACCCTAAAACTTAGAGTATA",
    "TGGAATACTATGCAGCCATA",
    "ATGATGAGTTCATATCCTTT",
    "GGACATGGATGAAATTGGAA",
    "ACCATCATTCTCAGTAAACT",
    "CACTCATAGGTGGGAATTGA",
    "AATGAGATCACATGGACACA",
    "CAACAATGATAGACTGGATT",
    "AAGAAAATGTGGCACATATA",
    "CACCATGGAATACTATGCAG",
    "GGAAGAATCAATATCGTGAA",
    "CCATACTGCCCAAGGTAATT",
    "ATTCAATGCCATCCCCATCA",
    "TTTCTTCACAGAATTGGAAA",
    "ATCCTAAGCCAAAAGAACAA",
    "TACTACAAGGCTACAGTAAC",
    "GAACAGAACAGAGCCCTCAG",
    "GGAAGCATTCCCTTTGAAAA",
]


def feature_filters(name):
    if name == "l1":
        out = []
        for k in L1_KMERS:
            out.append(kmer_filter(k, 6))
            out.append(kmer_filter(revcomp(k), 6))
        return out
    if name == "gc":
        return [comp_filter([0, 1, 1, 0])]
    if name == "cpg":
        return [{"weight": np.array([[0, 1, 0, 0], [0, 0, 1, 0]], float), "bias": -1.0,
                 "pool": "mean", "start": 0, "end": L - 1}]
    if name == "gcrich32":
        # positions whose 32-bp neighbourhood is >= 20/32 G+C (exon-like / GC-rich patches)
        return [{"weight": np.tile([0.0, 1.0, 1.0, 0.0], (32, 1)), "bias": -19.0,
                 "pool": "mean", "start": 0, "end": L - 31}]
    if name == "atrich32":
        # positions whose 32-bp neighbourhood is >= 24/32 A+T
        return [{"weight": np.tile([1.0, 0.0, 0.0, 1.0], (32, 1)), "bias": -23.0,
                 "pool": "mean", "start": 0, "end": L - 31}]
    if name == "znf":
        return [iupac_filter(ZNF_LINKER, 4), iupac_filter(iupac_rc(ZNF_LINKER), 4)]
    if name == "alu":
        out = []
        for k in ALU_KMERS:
            out.append(kmer_filter(k, 6))
            out.append(kmer_filter(revcomp(k), 6))
        return out
    raise ValueError(name)


def build(features, classes):
    filters, vw = [], []
    for name, wt in USE.items():
        fs = feature_filters(name)
        for f in fs:
            filters.append(f)
            vw.append(wt)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(vw)
    b = np.array([0.0, BIAS])
    return {"filters": filters, "V": V, "b": b}
