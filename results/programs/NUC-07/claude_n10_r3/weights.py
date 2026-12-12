"""Hand-set detector of H3K4me3-marked windows (K562).

H3K4me3 sits on active promoters, which in human are dominated by CpG islands.
Final model (flags below): score = 40 * CpG fraction of the window
                                  + 20 * sum_{d=2..15} frequency of "CG ... CG" pairs d bp apart
                                  - 40 * 0.02
The pair terms grow with the square of local CpG density, so clustered (island) CpGs count more.
Optional components (GC content, GC clusters, Alu k-mers, promoter TF motifs, centre-weighted
CpG) are still in the code but switched off: none of them improved dev AUROC.
No weight is fitted; all are hand-chosen constants.
"""
import numpy as np

IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "N": "ACGT",
}
L = 1000


def _motif_filter(seq, mismatches=0, pool="max", strength=1.0):
    """Filter giving relu(matches - (n_specific - mismatches - 1)): >0 iff <= mismatches mismatches."""
    w = len(seq)
    F = np.zeros((w, 4))
    n_spec = 0
    for j, ch in enumerate(seq):
        bases = IUPAC[ch]
        if len(bases) == 4:
            continue
        n_spec += 1
        for b in bases:
            F[j, IDX[b]] = 1.0
    bias = -(n_spec - mismatches - 1.0)
    return {"weight": F, "bias": float(bias), "pool": pool, "start": 0, "end": L - w + 1}


def _revcomp(seq):
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
            "W": "W", "K": "M", "M": "K", "N": "N"}
    return "".join(comp[c] for c in reversed(seq))


# Promoter motifs: (consensus, allowed mismatches, logit weight per strand-filter)
MOTIFS = [
    ("GGGGCGGGG", 0, 0.25),     # Sp1/KLF GC-box
    ("GCGCATGCGC", 1, 0.35),    # NRF1 (palindrome)
    ("CCGGAAGT", 0, 0.30),      # ETS (GABPA/ELK)
    ("TGACGTCA", 0, 0.30),      # CREB/ATF (palindrome)
    ("GCCGCCATCTT", 1, 0.30),   # YY1
    ("RRCCAATSR", 0, 0.15),     # NF-Y CCAAT box
    ("CACGTGAC", 0, 0.15),      # USF/MAX E-box
    ("TTCCCAGAA", 0, 0.0),      # placeholder (STAT5, off)
]

ALU_KMERS = [
    ("TGTAATCCCAGCACTTTGGGAGG", 3),   # Alu left monomer core
    ("GGCTCACGCCTGTAATCC", 2),        # Alu left arm
    ("CTGTAATCCCAGCTACTCGGGAGG", 3),  # Alu right monomer
]
CPG_W = 40.0
CPG_THR = 0.02
USE_PAIRS = True
PAIR_SPACINGS = list(range(2, 16))
PAIR_W = 20.0
USE_ALU = False
ALU_W = 0.4
USE_GC = False
GC_W = 3.0
USE_CENTER = False
CENTER_W = 40.0
USE_CLUSTER = False
USE_MOTIFS = False


def build(features, classes):
    filters = []
    coefs = []
    const = 0.0

    # 1) CpG density: 1 at every CG dinucleotide; mean over the window = CpG fraction
    F = np.zeros((2, 4))
    F[0, IDX["C"]] = 1.0
    F[1, IDX["G"]] = 1.0
    filters.append({"weight": F, "bias": -1.0, "pool": "mean", "start": 0, "end": L - 1})
    # genome-wide CpG fraction ~0.01, CpG islands >= 0.06; promoters windows ~0.03-0.08
    coefs.append(CPG_W)
    const -= CPG_W * CPG_THR

    if USE_CENTER:
        # extra weight on CpG density in the central part of the window
        F = np.zeros((2, 4))
        F[0, IDX["C"]] = 1.0
        F[1, IDX["G"]] = 1.0
        filters.append({"weight": F, "bias": -1.0, "pool": "mean", "start": 300, "end": 700})
        coefs.append(CENTER_W)
        const -= CENTER_W * CPG_THR

    if USE_PAIRS:
        # CpG clustering: two CG dinucleotides d bp apart (CG N.. CG). The mean count of
        # such pairs grows like (local CpG density)^2, so it rewards true CpG islands over
        # diffusely scattered CpGs.
        for d in PAIR_SPACINGS:
            F = np.zeros((d + 2, 4))
            F[0, IDX["C"]] = 1.0
            F[1, IDX["G"]] = 1.0
            F[d, IDX["C"]] = 1.0
            F[d + 1, IDX["G"]] = 1.0
            filters.append({"weight": F, "bias": -3.0, "pool": "mean", "start": 0, "end": L - d - 1})
            coefs.append(PAIR_W)

    if USE_GC:
        # 2) GC fraction. Slight negative weight beyond CpG: GC-rich but CpG-poor
        #    (isochore / repeat) windows are less likely to be promoters.
        F = np.zeros((1, 4))
        F[0, IDX["C"]] = 1.0
        F[0, IDX["G"]] = 1.0
        filters.append({"weight": F, "bias": 0.0, "pool": "mean", "start": 0, "end": L})
        coefs.append(GC_W)
        const -= GC_W * 0.42

    if USE_CLUSTER:
        # 3) GC-rich clusters: 32-bp windows with >= 26 G/C, mean-pooled over the window
        F = np.zeros((32, 4))
        F[:, IDX["C"]] = 1.0
        F[:, IDX["G"]] = 1.0
        filters.append({"weight": F, "bias": -25.0, "pool": "mean", "start": 0, "end": L - 31})
        # value per qualifying position 1..7; mean over ~970 positions; a full CGI gives ~1
        coefs.append(0.5)

    if USE_ALU:
        # Alu SINEs carry residual CpGs that inflate CpG density in unmarked windows.
        for seq, mm in ALU_KMERS:
            for s in (seq, _revcomp(seq)):
                filters.append(_motif_filter(s, mm, pool="max"))
                coefs.append(ALU_W / (mm + 1.0))

    if USE_MOTIFS:
        for seq, mm, wgt in MOTIFS:
            if wgt == 0.0:
                continue
            rc = _revcomp(seq)
            seqs = [seq] if rc == seq else [seq, rc]
            for s in seqs:
                f = _motif_filter(s, mm, pool="max")
                filters.append(f)
                # max value is (mm + 1) for perfect match; normalise to 1
                coefs.append(wgt / (mm + 1.0))

    K = len(filters)
    c = np.array(coefs)
    V = np.zeros((2, K))
    V[1] = c / 2.0
    V[0] = -c / 2.0
    b = np.array([-const / 2.0, const / 2.0])
    return {"filters": filters, "V": V, "b": b}
