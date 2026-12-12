"""Hand-written H3K36me3 (K562) detector.

H3K36me3 is deposited co-transcriptionally by SETD2 over the bodies of actively
transcribed genes (strongest towards 3' ends and over exons).  Without any data
we rely on sequence correlates of "inside an expressed gene" vs "random genome":

  * GC content: genes, and especially broadly expressed genes, sit in GC-rich
    isochores; gene deserts / heterochromatin are AT-rich.            (+)
  * CpG density: gene bodies of active genes keep more CpG than
    intergenic DNA.                                                     (+)
  * Alu elements: SINEs accumulate in gene-rich, GC-rich, open
    regions and in introns.                                             (+)
  * L1 elements: LINEs accumulate in AT-rich, gene-poor regions.       (-)
  * Very dense GC clusters (CpG-island like): TSS / CGI promoters are
    depleted of H3K36me3, so we damp the GC reward there.             (-)

Every number below is a hand-chosen constant (no fitting).
"""
import numpy as np

BASES = "ACGT"
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def onehot_filter(seq):
    w = np.zeros((len(seq), 4))
    for j, ch in enumerate(seq):
        w[j, BASES.index(ch)] = 1.0
    return w


# Alu consensus (AluY/AluS) fragments avoiding the CpG-dense parts that decay fast.
ALU_FRAGS = [
    "TGTAATCCCAGCACTTTGGG",
    "GCCTGTAGTCCCAGCTACTC",
    "CACTGCACTCCAGCCTGGGC",
    "CTAAAAATACAAAAAATTAG",
    "GGCTCACGCCTGTAATCCCA",
    "GAGGCTGAGGCAGGAGAATG",
]
# L1 (L1HS/L1PA) 3' end fragments; 5'-truncated copies keep the 3' end.
L1_FRAGS = [
    "CATGGCACATGTATACATAT",
    "TGTGCACATGTACCCTAAAA",
    "GGGTGCAGCACACCAACATG",
    "GGAGATATACCTAATGTAAA",
]


def build(features, classes):
    L = 1000
    filters = []
    wts = []  # contribution of each filter to score = logit[1] - logit[0]

    def add(weight, bias, pool, coef):
        w = np.asarray(weight, dtype=float)
        filters.append({"weight": w, "bias": float(bias), "pool": pool,
                        "start": 0, "end": L - w.shape[0] + 1})
        wts.append(float(coef))

    # 1. GC fraction (mean over window, in [0,1]).
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, "mean", 10.0)

    # 2. CpG dinucleotide density.
    cg = np.zeros((2, 4)); cg[0, 1] = 1.0; cg[1, 2] = 1.0
    add(cg, -1.0, "mean", 15.0)

    # 3. CpG-island-like GC clusters: >= 24 of 32 bp G/C, scaled to [0,1].
    gc32 = np.zeros((32, 4)); gc32[:, 1] = 1.0 / 9.0; gc32[:, 2] = 1.0 / 9.0
    add(gc32, -23.0 / 9.0, "mean", -3.0)

    # 4. Alu matches (both strands), allow 4 mismatches out of 20; max-pooled,
    #    scaled so a perfect hit gives 1.
    for frag in ALU_FRAGS:
        for s in (frag, revcomp(frag)):
            add(onehot_filter(s) / 5.0, -15.0 / 5.0, "max", 0.15)

    # 5. L1 3' end matches (both strands), same scheme, negative.
    for frag in L1_FRAGS:
        for s in (frag, revcomp(frag)):
            add(onehot_filter(s) / 5.0, -15.0 / 5.0, "max", -0.15)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(wts)
    # Threshold near the expected class boundary (~44% GC, typical CpG).
    b = np.array([0.0, -10.0 * 0.44 - 15.0 * 0.009])
    return {"filters": filters, "V": V, "b": b}
