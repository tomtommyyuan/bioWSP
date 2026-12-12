"""Hand-set sequence features for human candidate enhancer recognition.

No parameters are learned.  The only dependency is numpy; build performs no
I/O and uses no random numbers.  Motif strings are deliberately approximate
family consensuses, not purported experimental position-weight matrices.
"""

import numpy as np


_BASES = "ACGT"
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}

# Family, consensus, mismatch allowance, contribution of a perfect site.
# Short motifs have strict thresholds; longer motifs allow a weak response
# to one mismatch.  Overlapping families receive smaller individual weights.
_MOTIFS = (
    ("AP1",       "TGASTCA",        1.10, 0.55),
    ("CREB_ATF",  "TGACGTCA",       1.20, 0.40),
    ("ETS",       "MGGAWGT",        0.80, 0.38),
    ("SPI1_PU1",  "RRRGGAAGT",      1.10, 0.24),
    ("SP1",       "GGGCGGG",        1.10, 0.26),
    ("KLF",       "CCACCC",         0.75, 0.20),
    ("GATA",      "WGATAR",         0.50, 0.20),
    ("RUNX",      "TGTGGT",         0.75, 0.30),
    ("CEBP",      "TTGCGCAA",       1.25, 0.40),
    ("TEAD",      "CATTCC",         0.75, 0.35),
    ("FOX",       "TRTTTRY",        0.75, 0.24),
    ("SOX",       "CWTTGTT",        0.90, 0.26),
    ("POU_OCT",   "ATGCAAAT",       1.25, 0.30),
    ("MEF2",      "YTAWWWWTAR",     0.75, 0.30),
    ("NFKB",      "GGGRNNYYCC",     0.90, 0.35),
    ("STAT",      "TTCNNNGAA",      0.75, 0.32),
    ("IRF",       "GAAANNGAAA",     1.25, 0.33),
    ("SMAD",      "GTCTAGAC",       1.25, 0.24),
    ("TCF_LEF",   "SCTTTGWW",       0.90, 0.26),
    ("NR",        "AGGTCA",         0.75, 0.18),
    ("NF1",       "TTGGCNNNNNGCCAA", 1.60, 0.42),
    ("RFX",       "GTNRCCNNRGYAAC",  1.30, 0.25),
    ("YY1",       "CGCCATNTT",      1.10, 0.20),
    ("NRF1",      "GCGCATGCGC",     1.40, 0.18),
    ("TFAP2",     "GCCNNNGGC",      0.75, 0.28),
    ("BHLH",      "CAGGTG",         0.75, 0.24),
    ("AP4",       "CAGCTG",         0.75, 0.22),
    ("MYC_USF",   "CACGTG",         0.75, 0.27),
)

# Small additional contributions per site in the central 272 bases.
# The broad E-box is useful as a density feature, but too common to justify
# a large presence/absence contribution.
_DENSITY_MOTIFS = (
    ("TGASTCA", 1.10, 0.100),
    ("MGGAWGT", 0.80, 0.055),
    ("WGATAR",  0.50, 0.035),
    ("CANNTG",  0.45, 0.035),
)


def _motif_weights(consensus, allowance):
    """Return a normalized, information-weighted consensus detector.

    A specified base contributes one match unit; a two-base ambiguity
    contributes half a unit; N contributes zero.  A perfect match activates
    at one, and mismatches reduce activation by their information weight
    divided by allowance.  An unknown input base cannot supply match credit.
    """
    weight = np.zeros((len(consensus), 4), dtype=np.float64)
    total = 0.0
    for position, symbol in enumerate(consensus):
        allowed = _IUPAC[symbol]
        information = 0.5 * np.log2(4.0 / len(allowed))
        total += information
        for base in allowed:
            weight[position, _BASES.index(base)] = information / allowance
    bias = 1.0 - total / allowance
    return weight, float(bias)


def build(features, classes):
    """Return the prescribed single-layer convolutional model."""
    class_names = list(classes)
    if len(class_names) != 2 or set(class_names) != {"no_enhancer", "enhancer"}:
        raise ValueError("Expected the no_enhancer and enhancer classes")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="max", margin=0):
        weight = np.asarray(weight, dtype=np.float64)
        width = weight.shape[0]
        # Symmetric pooling makes reverse-complement pairs exactly invariant.
        start = int(margin)
        end = 401 - width - start
        filters.append({
            "weight": weight.copy(),
            "bias": float(bias),
            "pool": pool,
            "start": start,
            "end": end,
        })
        coefficients.append(float(coefficient))

    def add_motif(consensus, allowance, contribution, pool="max", margin=0):
        weight, bias = _motif_weights(consensus, allowance)
        coefficient = contribution
        if pool == "mean":
            # Turn the average activation into a soft site count.
            coefficient *= 401 - len(consensus) - 2 * margin
        add(weight, bias, coefficient, pool, margin)
        reverse_complement = weight[::-1, ::-1]
        if not np.array_equal(weight, reverse_complement):
            add(reverse_complement, bias, coefficient, pool, margin)

    # Five composition features.  GC enrichment and reduced CpG depletion
    # are useful broad priors for accessible regulatory DNA.  Central features
    # provide only a modest preference: all motifs also scan the whole window.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc, 0.0, 5.0, pool="mean")
    add(gc, 0.0, 2.0, pool="mean", margin=64)
    add(np.repeat(gc / 32.0, 32, axis=0), -0.55, 2.0, pool="mean")
    cpg, cpg_bias = _motif_weights("CG", 1.0)
    add(cpg, cpg_bias, 7.0, pool="mean")
    add(cpg, cpg_bias, 3.0, pool="mean", margin=64)

    # Eight repeat features.  Max pooling bounds each penalty, so one repeat
    # cannot acquire an arbitrarily large negative contribution.
    add_motif("AAAAAAAAAAAA",   1.10, -0.65)
    add_motif("CCCCCCCCCCCC",   1.10, -1.00)
    add_motif("ACACACACACACAC", 1.10, -0.80)
    add_motif("ATATATATATATAT", 1.10, -0.70)
    add_motif("CGCGCGCGCGCGCG", 1.10, -1.50)

    # Forty-five motif-presence channels, covering both orientations without
    # duplicating self-reverse-complement consensuses.
    for _, consensus, allowance, contribution in _MOTIFS:
        add_motif(consensus, allowance, contribution)

    # Six central motif-density channels complement the saturating max pools.
    for consensus, allowance, contribution in _DENSITY_MOTIFS:
        add_motif(consensus, allowance, contribution, pool="mean", margin=64)

    if len(filters) != 64:
        raise AssertionError("The hand-written design must have 64 filters")

    coefficients = np.asarray(coefficients, dtype=np.float64)
    V = np.empty((2, len(filters)), dtype=np.float64)
    b = np.empty(2, dtype=np.float64)
    positive = class_names.index("enhancer")
    negative = class_names.index("no_enhancer")
    V[positive] = 0.5 * coefficients
    V[negative] = -0.5 * coefficients

    # A hand-set operating point, not an estimated probability calibration.
    # This intercept has no effect on AUROC.
    score_bias = -4.0
    b[positive] = 0.5 * score_bias
    b[negative] = -0.5 * score_bias
    return {"filters": filters, "V": V, "b": b}
