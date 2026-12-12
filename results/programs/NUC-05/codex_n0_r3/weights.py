"""Hand-specified sequence features for human TATA-less promoters.

There is no training, external state, or data-dependent parameter selection.
The returned logit difference is a fixed, additive sequence score.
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


def _rc(sequence):
    return sequence.translate(_COMPLEMENT)[::-1]


def build(features, classes):
    if list(classes) != ["no_promoter", "promoter"]:
        raise ValueError("Expected classes: no_promoter, promoter")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", region=(0, 300),
            starts=None):
        weight = np.asarray(weight, dtype=np.float32)
        width = weight.shape[0]
        # A region specifies included bases; starts specifies convolution indices.
        start, end = starts if starts is not None else (
            region[0], region[1] - width + 1
        )
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def motif(sequence, coefficient, slack=1.0, pool="max",
              region=(0, 144), starts=None):
        # Perfect match -> 1; each mismatch subtracts 1/slack, then ReLU.
        # N is a true wildcard, contributing neither weight nor threshold.
        weight = np.zeros((len(sequence), 4), dtype=np.float32)
        informative = 0
        for j, symbol in enumerate(sequence):
            if symbol != "N":
                informative += 1
                for base in _IUPAC[symbol]:
                    weight[j, _BASES.index(base)] = 1.0 / slack
        add(weight, 1.0 - informative / slack, coefficient, pool,
            region, starts)

    def both_strands(sequence, coefficient, slack=1.0, region=(0, 144)):
        motif(sequence, coefficient, slack, region=region)
        reverse = _rc(sequence)
        if reverse != sequence:
            motif(reverse, coefficient, slack, region=region)

    # CpG islands are the principal sequence signature. The first 96 bases
    # contain either annotated TSS and receive an additional, moderate weight.
    # GpC provides a composition-matched control for CpG enrichment: high GC
    # alone should not be as convincing as high GC with retained CpG sites.
    for region, gc_weight, cpg_weight, gpc_weight in (
        ((0, 300), 4.0, 40.0, -8.0),
        ((0, 96), 2.0, 18.0, -4.0),
    ):
        add([[0.0, 1.0, 1.0, 0.0]], 0.0, gc_weight, region=region)
        motif("CG", cpg_weight, pool="mean", region=region)
        motif("GC", gpc_weight, pool="mean", region=region)

    # Soft local GC thresholds describe the extent of GC-rich sequence.
    # Mean pooling prevents a single short GC box from representing an island.
    gc32 = np.tile([0.0, 1.0 / 32.0, 1.0 / 32.0, 0.0], (32, 1))
    for region, excess_weight, deficit_weight in (
        ((0, 300), 2.0, -1.0),
        ((0, 96), 1.0, -1.0),
    ):
        add(gc32, -0.50, excess_weight, region=region)
        add(-gc32, 0.35, deficit_weight, region=region)

    # Modest evidence from common promoter-associated transcription factors.
    # Both binding orientations are allowed; palindromes occur only once.
    for sequence, coefficient, slack in (
        ("GGGCGG",       0.20, 1.0),  # SP1 / GC box
        ("CCCRCCC",      0.12, 1.0),  # KLF-like C-rich box
        ("CCGGAWR",      0.22, 1.0),  # ETS / GABP
        ("YGCGCAYGCGCR", 0.30, 2.0),  # NRF1
        ("TTTSSCGC",     0.20, 1.5),  # E2F
        ("CCAAT",        0.12, 1.0),  # NF-Y
        ("CGCCATNTT",    0.22, 1.5),  # YY1
        ("TGACGTCA",     0.20, 1.0),  # CREB, palindromic
        ("CACGTG",       0.10, 1.0),  # USF, palindromic
    ):
        both_strands(sequence, coefficient, slack)

    # Initiation sites have a pyrimidine/purine preference. The minus-strand
    # YR pair appears at positions 10:12 on the supplied forward strand.
    motif("YR", 0.35, starts=(48, 49))
    motif("YR", 0.35, starts=(10, 11))
    # Human initiator BBCABW: its A is at +1, index 3 in the motif.
    # A one-base tolerance accommodates dispersed initiation / annotation.
    motif("BBCABW", 0.25, slack=1.5, starts=(45, 48))
    motif(_rc("BBCABW"), 0.25, slack=1.5, starts=(7, 10))

    # Only a small penalty: the task excludes annotated TATA promoters, but
    # incidental TATA-like words need not imply a functional TATA box.
    motif("TATAWAAR", -0.20, starts=(16, 27))
    motif(_rc("TATAWAAR"), -0.20, starts=(26, 37))

    # Conserved Alu fragments help reject GC/CpG-rich interspersed repeats.
    # Long matches are required; the penalty is modest and strand symmetric.
    for sequence, coefficient, slack in (
        ("GGCCGGGCGCGGTGGCTCAC", -0.65, 4.0),
        ("CCTGTAATCCCAGCACTTT",  -0.80, 3.5),
        ("GAGGTCAGGAGTTCGAGACC", -0.65, 4.0),
        ("GAGGTTGCAGTGAGCCGAG", -0.65, 4.0),
    ):
        both_strands(sequence, coefficient, slack, region=(0, 300))

    # Repeat penalties measure occupied sequence, not merely repeat presence.
    # Thus an isolated short repeat contributes little. All phases are included
    # so a long repeat has approximately unit total occupancy across its phase
    # filters. CpG-rich repeat penalties offset their inflated CpG counts.
    for base in _BASES:
        motif(base * 12, -8.0 if base in "CG" else -2.0,
              pool="mean", region=(0, 300))

    for unit in ("AC", "AG", "AT", "CG", "CT", "GT"):
        coefficient = -36.0 if unit == "CG" else -4.0
        for phase in range(2):
            rotated = unit[phase:] + unit[:phase]
            motif(rotated * 6, coefficient, pool="mean", region=(0, 300))

    for unit in ("CCG", "CGG"):
        for phase in range(3):
            rotated = unit[phase:] + unit[:phase]
            motif(rotated * 4, -24.0, pool="mean", region=(0, 300))

    # This intercept is a qualitative prior, not a fitted calibration. It puts
    # moderately GC-rich, CpG-retaining sequence near the decision boundary.
    # AUROC depends only on the ordering, not on this intercept.
    v = np.zeros((2, len(filters)), dtype=np.float32)
    v[1] = np.asarray(coefficients, dtype=np.float32)
    return {
        "filters": filters,
        "V": v,
        "b": np.asarray([0.0, -4.6], dtype=np.float32),
    }
