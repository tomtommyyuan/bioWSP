"""A hand-specified, strand-symmetric model of human enhancer sequence.

There is deliberately no training, fitted parameter, or external motif database.
The consensus sites and all strengths below are biological priors.  A motif
filter reports the fraction of a small mismatch budget left at each position.
"""

import numpy as np


_BASES = "ACGT"
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}


def build(features, classes):
    """Return the fixed filters and classifier in the requested class order."""
    classes = list(classes)
    if len(classes) != 2 or set(classes) != {"no_enhancer", "enhancer"}:
        raise ValueError("Expected the enhancer and no_enhancer classes")

    filters = []
    coefficients = []

    def add(weight, bias, pool, coefficient, flank=0, count=False):
        weight = np.asarray(weight, dtype=np.float64)
        width = weight.shape[0]
        start, end = flank, 401 - width - flank
        filters.append({
            "weight": weight.copy(), "bias": float(bias), "pool": pool,
            "start": start, "end": end,
        })
        # A mean-pooled site detector becomes a soft site count.  This is an
        # exact unit conversion, not an estimated or fitted normalization.
        coefficients.append(float(coefficient * (end - start) if count
                                  else coefficient))

    def motif(consensus, strength, *, pool="mean", flank=40,
              importance=None, budget=1.25):
        # Specificity in bits makes ambiguous positions less influential.
        # N positions are true spacers, with zero weight on every base.
        weight = np.zeros((len(consensus), 4), dtype=np.float64)
        if importance is None:
            importance = [1.0] * len(consensus)
        total = 0.0
        for j, (code, factor) in enumerate(zip(consensus, importance)):
            allowed = _IUPAC[code]
            value = (2.0 - np.log2(len(allowed))) * factor
            total += value
            for c, base in enumerate(_BASES):
                if base in allowed:
                    weight[j, c] = value / budget
        bias = 1.0 - total / budget
        add(weight, bias, pool, strength, flank, count=(pool == "mean"))
        reverse = weight[::-1, ::-1]
        if not np.array_equal(weight, reverse):
            add(reverse, bias, pool, strength, flank, count=(pool == "mean"))

    # Accessible human regulatory DNA is often GC-rich relative to genomic
    # background.  The central 240 bp receive more weight, since these windows
    # contain a candidate element rather than an arbitrarily long locus.
    add([[0, 1, 1, 0]], 0, "mean", 4.0)
    add([[0, 1, 1, 0]], 0, "mean", 6.0, flank=80)

    # A CpG activates only when both bases are present.  The separate central
    # contribution is deliberately small: CpG-rich sequence is not specific
    # to enhancers, and enhancer-like cCREs need not be CpG islands.
    cpg = [[0, 1, 0, 0], [0, 0, 1, 0]]
    add(cpg, -1, "mean", 0.075, count=True)
    add(cpg, -1, "mean", 0.045, flank=80, count=True)

    # Consensus cores represent multiple cell types, not a particular tissue.
    # Most short sites use a mean pool to reward multiple binding sites.
    # Max pools keep low-complexity-prone and long sites from accumulating an
    # excessive contribution.  Palindromic filters are added just once.

    # AP-1 and CREB: a shared, accessible-regulatory-sequence signature.
    motif("TGASTCA", 0.42)
    motif("TGACGTCA", 0.32, pool="max", budget=2.25)

    # ETS: the GGA core is strict; mismatches in the weaker flanks are allowed.
    motif("SMGGAWGT", 0.30,
          importance=[0.45, 0.45, 1, 1, 1, 1, 0.45, 0.45], budget=1.35)
    motif("WGATAR", 0.20)                         # GATA factors
    motif("TGTGGT", 0.22)                         # RUNX
    motif("RTTGCGYAAY", 0.30, pool="max", budget=2.25)  # C/EBP
    motif("CATTCC", 0.24)                         # TEAD
    motif("CASSTG", 0.16)                         # common bHLH E-boxes

    # AT-rich lineage-factor sites provide evidence in low-GC enhancers too.
    motif("YTAWWWWTAR", 0.22, pool="max")          # MEF2
    motif("TRTTTRY", 0.14, pool="max")            # FOX family
    motif("CATTGTT", 0.18, pool="max", budget=2.25)  # SOX
    motif("ATGCAAAT", 0.25, pool="max", budget=2.25)  # POU/OCT
    motif("SCTTTGATS", 0.20, pool="max")           # TCF/LEF
    motif("GTTAATNATTAAC", 0.24, pool="max", budget=3.0)  # HNF1

    # Nuclear receptors: paired half-sites distinguish them from isolated
    # short words.  DR1 is used by HNF4 and several RXR heterodimers.
    motif("RGGTCANRGGTCA", 0.28, pool="max", budget=3.0)
    motif("AGGTCANNNTGACCT", 0.28, pool="max", budget=3.0)

    # Signal-responsive enhancer families.
    motif("GGGRNNYYCC", 0.22, pool="max")           # NF-kappaB
    motif("TTCNNNGAA", 0.18, pool="max")           # STAT
    motif("GAAANNGAAA", 0.20, pool="max", budget=2.25)  # IRF
    motif("GTCTAGAC", 0.16, pool="max", budget=2.25)  # SMAD
    motif("RRRCWWGYYY", 0.12, pool="max")          # p53-family half-site

    # Additional broadly used or lineage-specific regulatory factors.
    motif("GGGCGGG", 0.13, pool="max", budget=2.25)  # SP/KLF
    motif("YGCGCAYGCGCR", 0.16, pool="max", budget=2.5)  # NRF1
    motif("CCAAT", 0.10, pool="max")               # NF-Y
    motif("GTNRCCNNRGYAAC", 0.18, pool="max", budget=2.5)  # RFX
    motif("CCWWWWWWGG", 0.18, pool="max")          # SRF
    motif("GCCNNNGGC", 0.18, pool="max")           # TFAP2
    motif("GACCACCCA", 0.18, pool="max", budget=2.25)  # GLI
    motif("TGCTGAGTCA", 0.18, pool="max", budget=2.25)  # MAF/BACH
    motif("GCGKGGGCG", 0.12, pool="max", budget=2.25)  # EGR

    # CTCF is much less specific for enhancer-like elements than AP-1, so its
    # contribution is small even for a good match to its GC-rich core.
    motif("CCGCGNGGNGGCAG", 0.08, pool="max", budget=3.0)

    # Alu repeats are GC-rich and carry incidental TF words.  This conserved
    # segment is a cautious negative prior, not a categorical repeat veto.
    motif("CCTGTAATCCCAG", -0.85, pool="max", flank=0, budget=5.0)
    motif("AAAAAAAAAAAA", -0.30, pool="max", flank=0, budget=5.0)
    motif("CCCCCCCCCCCC", -0.20, pool="max", flank=0, budget=5.0)

    if not 1 <= len(filters) <= 64:
        raise AssertionError("The hand-written filter bank exceeds its budget")

    # This intercept is a prior, not a calibration: a roughly 44%-GC window
    # with a few CpGs and a few motif hits should lie near the decision boundary.
    # AUROC is independent of this intercept.
    intercept = -5.6
    V = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = classes.index("enhancer")
    negative = classes.index("no_enhancer")
    V[positive] = 0.5 * np.asarray(coefficients)
    V[negative] = -V[positive]
    b[positive], b[negative] = 0.5 * intercept, -0.5 * intercept
    return {"filters": filters, "V": V, "b": b}
