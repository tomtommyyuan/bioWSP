"""Hand-written, untrained DNA priors for H3K4me3 in K562 cells.

All coefficients are fixed biological heuristics. There is no data access,
parameter estimation, random initialization, or learned sequence model.
"""

import numpy as np


_BASES = "ACGT"
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}
_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


def _reverse_complement(motif):
    return motif.translate(_COMPLEMENT)[::-1]


def _motif_filter(motif, mismatches=0):
    """Return a consensus detector: exact=1; tolerated mismatches taper to 0.

    N positions are unconstrained. With one tolerated mismatch, exact and
    one-mismatch matches activate at 1 and 1/2, respectively. A second
    mismatch gives zero after ReLU. Unknown input bases cannot match an
    informative position.
    """
    weight = np.zeros((len(motif), 4), dtype=np.float64)
    informative = 0
    scale = 1.0 / (mismatches + 1)
    for position, symbol in enumerate(motif):
        if symbol == "N":
            continue
        informative += 1
        for base in _IUPAC[symbol]:
            weight[position, _BASES.index(base)] = scale
    bias = -(informative - mismatches - 1) * scale
    return weight, float(bias)


def build(features, classes):
    """Build the fixed model, using A,C,G,T channels and the stated classes."""
    if list(classes) != ["no_H3K4me3", "H3K4me3"]:
        raise ValueError("Expected classes: no_H3K4me3, H3K4me3")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", region=(0, 1000)):
        # region describes bases; include only starts whose entire filter
        # lies in that region. All regions are symmetric about the window.
        width = weight.shape[0]
        left, right = region
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64),
            "bias": float(bias),
            "pool": pool,
            "start": int(left),
            "end": int(right - width + 1),
        })
        coefficients.append(float(coefficient))

    def motif(pattern, coefficient, pool="mean", mismatches=0,
              region=(0, 1000)):
        weight, bias = _motif_filter(pattern, mismatches)
        add(weight, bias, coefficient, pool, region)

    def both_strands(pattern, coefficient, mismatches=0,
                     region=(0, 1000)):
        motif(pattern, coefficient, "max", mismatches, region)
        reverse = _reverse_complement(pattern)
        if reverse != pattern:
            motif(reverse, coefficient, "max", mismatches, region)

    def gc_window(threshold, coefficient, pool="mean"):
        weight = np.zeros((32, 4), dtype=np.float64)
        weight[:, 1:3] = 1.0 / 32.0
        add(weight, -threshold, coefficient, pool)

    def gc_context_cpg(threshold, coefficient, pool="mean"):
        # The middle two positions must be CG. Their weights dominate the
        # entire flank contribution, so a missing anchor always gates off.
        # Given CG, activation is max(0, flank_GC_fraction - threshold).
        weight = np.zeros((32, 4), dtype=np.float64)
        weight[:, 1:3] = 1.0 / 30.0
        weight[15:17, :] = 0.0
        weight[15, 1] = 2.0
        weight[16, 2] = 2.0
        add(weight, -4.0 - threshold, coefficient, pool)

    # Broad promoter composition. CpG carries more evidence than GC alone.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc, 0.0, 3.5)
    add(gc, 0.0, 0.75, region=(250, 750))
    motif("CG", 24.0)
    motif("CG", 6.0, region=(250, 750))

    # A small counterweight for the two complementary products of CpG
    # deamination. This is a sequence prior, not a methylation measurement.
    motif("CA", -1.5)
    motif("TG", -1.5)

    # Sliding local composition detects islands diluted by their flanks.
    gc_window(0.50, 3.0)
    gc_window(0.625, 4.0)
    gc_window(0.625, 1.2, "max")
    gc_context_cpg(0.50, 40.0)
    gc_context_cpg(0.65, 30.0)
    gc_context_cpg(0.60, 0.8, "max")

    # Nearby CpG pairs distinguish clustered CpGs from isolated occurrences.
    # Every pattern in this group is its own reverse complement.
    for spacer, coefficient in ((0, 20.0), (1, 16.0), (2, 12.0), (3, 10.0)):
        motif("CG" + "N" * spacer + "CG", coefficient)
    motif("CGCG", 0.16, "max")

    # Smaller bonuses for common promoter-associated recognition sequences.
    # These are hand-written consensuses, not imported or fitted PWMs.
    # Summing equal-weight strand partners makes the entire model invariant
    # to reverse complementation. Palindromes are included only once.
    both_strands("GGGCGG", 0.24)                 # SP1 / GC box
    both_strands("CCGGAAGT", 0.20, 1)           # ETS / GABP
    both_strands("YGCGCAYGCGCR", 0.35, 1)       # NRF1
    both_strands("TTTSSCGC", 0.16)              # E2F-like promoter motif
    both_strands("CGCCATNTT", 0.18, 1)          # YY1
    both_strands("CACGTG", 0.20)                # USF / MYC E-box
    both_strands("TGACGTCA", 0.12)              # CRE
    both_strands("CCAAT", 0.08, region=(200, 800))    # NF-Y
    both_strands("TATAWAWR", 0.12, region=(200, 800)) # TATA-like core

    # Alu repeats can be GC/CpG rich without being active Pol-II promoters.
    # Modest penalties for two characteristic segments avoid allowing one
    # repeat match to overwhelm strong promoter composition evidence.
    both_strands("GTAATCCCAGCACTTTGGG", -0.35, 1)
    both_strands("GTAGTCCCAGCTACTCGGG", -0.35, 1)

    beta = np.asarray(coefficients, dtype=np.float64)
    # Only the logit difference matters. The intercept is a hand-set
    # operating point and has no effect on AUROC; it is not calibrated.
    return {
        "filters": filters,
        "V": np.stack((-0.5 * beta, 0.5 * beta)),
        "b": np.array([1.75, -1.75], dtype=np.float64),
    }
