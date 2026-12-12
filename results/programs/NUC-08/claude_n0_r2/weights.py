"""Hand-set detector of H3K36me3-marked 1-kb windows in K562 (no training).

H3K36me3 is deposited co-transcriptionally by SETD2 over the bodies of actively
transcribed genes (rising toward 3' ends, enriched in exons). Sequence-wise, the
marked windows are therefore drawn from gene bodies in gene-dense, GC-rich,
Alu-rich isochores, while unmarked windows are dominated by intergenic, AT-rich,
L1-rich, gene-poor DNA. The model scores:
  + G+C content (mean pooled)
  + Alu SINE fragments on either strand (max pooled; Alus concentrate in introns
    of gene-rich regions)
  + diffuse CpG dinucleotide density (gene-dense regions)
  - dense CpG-island clusters (CGI promoters carry H3K4me3, not H3K36me3)
  - long A/T-only stretches (AT-rich gene deserts, L1-rich DNA)
  + splice-acceptor-like motifs on either strand (exon/intron boundaries)
"""
import numpy as np

BASES = "ACGT"
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def _rc(s):
    return "".join(COMP[c] for c in reversed(s))


def _onehot(s, match=1.0, other=0.0):
    w = np.full((len(s), 4), other, dtype=float)
    for i, c in enumerate(s):
        if c in BASES:
            w[i, BASES.index(c)] = match
        elif c == "Y":  # pyrimidine
            w[i, 1] = match * 0.5
            w[i, 3] = match * 0.5
        elif c == "N":
            w[i, :] = 0.0
    return w


def _filt(weight, bias, pool, start=0, end=None):
    w = weight.shape[0]
    if end is None:
        end = 1001 - w
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias),
            "pool": pool, "start": int(start), "end": int(end)}


# Fragments of the Alu Y/S consensus (both monomers), 24 bp each.
ALU_KMERS = [
    "CCTGTAATCCCAGCACTTTGGGAG",  # left monomer, around the A-box
    "GAGGCGGGCGGATCACGAGGTCAG",  # left monomer 3' half
    "CCTGTAGTCCCAGCTACTCGGGAG",  # right monomer
    "GCACTCCAGCCTGGGCGACAGAGC",  # right monomer 3' end
]


def build(features, classes):
    filters = []
    coefs = []

    # 1) GC fraction (mean of a G/C indicator).  ~16 per unit GC ~ 1 per SD.
    w = np.zeros((1, 4)); w[0, 1] = 1.0; w[0, 2] = 1.0
    filters.append(_filt(w, 0.0, "mean")); coefs.append(16.0)
    gc_center = 0.43

    # 2) CpG dinucleotide density (diffuse): relu(C + G - 1) = 1 only on "CG".
    w = np.zeros((2, 4)); w[0, 1] = 1.0; w[1, 2] = 1.0
    filters.append(_filt(w, -1.0, "mean")); coefs.append(15.0)
    cpg_center = 0.012

    # 3) CpG-island-like core: 32-bp stretches with > 24/32 G+C (75% GC).
    #    Each G/C scores 0.5, so relu(0.5*nGC - 12) fires above 24 G/C.
    #    Such cores are typical of CGI promoters (H3K4me3, not H3K36me3).
    w = np.zeros((32, 4)); w[:, 1] = 0.5; w[:, 2] = 0.5
    filters.append(_filt(w, -12.0, "mean")); coefs.append(-6.0)

    # 4) Long A/T-only runs (>= 11 of 12 A/T) -> AT-rich, gene-poor DNA.
    w = np.zeros((12, 4)); w[:, 0] = 1.0; w[:, 3] = 1.0
    filters.append(_filt(w, -10.0, "mean")); coefs.append(-8.0)

    # 5) Alu fragments, both strands, max pooled; fires at >= 17/24 matches.
    for k in ALU_KMERS:
        for s in (k, _rc(k)):
            filters.append(_filt(_onehot(s), -16.0, "max")); coefs.append(0.05)

    # 6) Splice acceptor: (Y)12 N C A G | G, both strands; weak exon proxy.
    acc = "YYYYYYYYYYYYNCAGG"
    wacc = _onehot(acc)
    wacc[13:16] *= 2.5  # core CAG must be present
    wacc[16] *= 1.0
    thr = 0.5 * 12 * 0.85 + 2.5 * 3 + 1.0  # ~ strong tract + full core
    for wt in (wacc, wacc[::-1, ::-1].copy()):  # reverse complement
        filters.append(_filt(wt, -thr, "max")); coefs.append(0.25)

    K = len(filters)
    coefs = np.asarray(coefs, dtype=float)
    V = np.zeros((2, K))
    V[1] = coefs / 2.0
    V[0] = -coefs / 2.0
    # Approximate centering: subtract expected contributions for a typical window.
    offset = 16.0 * gc_center + 15.0 * cpg_center + 0.05 * 8 * 1.0 + 0.25 * 2 * 0.5
    b = np.array([offset / 2.0, -offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
