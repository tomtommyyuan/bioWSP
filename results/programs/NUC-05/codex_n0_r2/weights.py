"""Hand-specified sequence evidence for human promoters without a TATA box.

There are no learned parameters, data-dependent estimates, or external inputs.
The coefficients below express qualitative biological priors in score units.
"""

import numpy as np


def build(features, classes):
    if len(classes) != 2 or set(classes) != {"no_promoter", "promoter"}:
        raise ValueError("Expected the no_promoter and promoter classes")

    filters = []
    coefficients = []
    bases = "ACGT"
    alphabet = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
        "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
        "H": "ACT", "V": "ACG", "N": "ACGT",
    }
    complements = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float32)
        if end is None:
            end = 301 - len(weight)
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def motif(sequence, coefficient, pool="max", start=0, end=None,
              tolerance=1.0):
        # A perfect match activates to one. Each incompatible informative
        # position subtracts 1/tolerance, followed by ReLU. N is a wildcard,
        # not evidence: its entire weight row is zero.
        weight = np.zeros((len(sequence), 4), dtype=np.float32)
        informative = 0
        for position, symbol in enumerate(sequence):
            if symbol != "N":
                informative += 1
                for base in alphabet[symbol]:
                    weight[position, bases.index(base)] = 1.0 / tolerance
        add(weight, 1.0 - informative / tolerance, coefficient,
            pool, start, end)

    def both_strands(sequence, coefficient, **kwargs):
        motif(sequence, coefficient, **kwargs)
        reverse = sequence.translate(complements)[::-1]
        if reverse != sequence:
            motif(reverse, coefficient, **kwargs)

    # CpG islands are the strongest sequence prior for TATA-less promoters.
    # The first 80 bases contain the annotated core for either gene strand.
    # Mean pooling measures density rather than the mere presence of a CpG.
    gc = [[0.0, 1.0, 1.0, 0.0]]
    add(gc, 0.0, 2.2)
    add(gc, 0.0, 0.7, end=80)
    motif("CG", 13.0, pool="mean")
    motif("CG", 6.0, pool="mean", end=79)

    # A small GpC correction distinguishes retained CpGs from generic GC
    # enrichment. This is a linear contrast, not an observed/expected ratio.
    motif("GC", -2.0, pool="mean")

    # Reward sustained GC enrichment, with a capped marginal contribution
    # above 75% GC. Paired hinges implement min(max(local_GC-.5, 0), .25).
    gc32 = np.tile(np.asarray(gc, dtype=np.float32) / 32.0, (32, 1))
    add(gc32, -0.50, 3.0)
    add(gc32, -0.75, -3.0)
    add(gc32, -0.50, 1.5, end=49)
    add(gc32, -0.75, -1.5, end=49)

    # Nearby CpGs provide a little extra support for an unmethylated-island
    # sequence signature. Methylation itself is not observable in this input.
    motif("CGCG", 2.0, pool="mean")
    motif("CGNNCG", 2.0, pool="mean")
    motif("CGNNNNCG", 2.0, pool="mean")

    # Short consensus approximations, not fitted PWMs. TF binding sites can
    # occur in either orientation regardless of the gene's transcription
    # direction. The broad region includes upstream sites in minus-strand
    # examples; SP1 receives an additional small core-proximity contribution.
    both_strands("GGGCGG", 0.42, end=195, tolerance=1.5)      # SP1
    both_strands("GGGCGG", 0.18, end=60, tolerance=1.5)
    both_strands("CCGGAAG", 0.45, end=194, tolerance=1.5)     # ETS/GABP
    both_strands("TTTSSCGC", 0.42, end=193, tolerance=1.5)    # E2F
    both_strands("GCGCATGCGC", 0.55, end=191, tolerance=2.0)  # NRF1
    both_strands("TGACGTCA", 0.40, end=193, tolerance=1.5)    # CREB
    both_strands("CACGTG", 0.20, end=195)                    # USF/E-box
    both_strands("CCAAT", 0.15, end=176)                     # NF-Y
    both_strands("CGCCATNTT", 0.35, end=82, tolerance=1.5)    # YY1
    both_strands("GGGGTGGGG", 0.18, end=192, tolerance=1.5)   # SP/KLF

    # The initiator's A is at offset 2 in YYANWYY; on the reference reverse
    # complement it is the T at offset 4. Thus the central starts are 47 and
    # 6 for TSS coordinates 49 and 10, respectively. Allow +/-3 bases because
    # broad promoters need not have a single sharply specified initiator.
    motif("YYANWYY", 0.18, start=44, end=51)
    motif("RRWNTRR", 0.18, start=3, end=10)

    # Only a small penalty for a TATA-like sequence at the expected upstream
    # positions. A chance TATA elsewhere in the window is not disqualifying.
    motif("TATAWAWR", -0.15, start=14, end=25)
    motif("YWTWTATA", -0.15, start=28, end=39)

    # Long perfect simple repeats should not masquerade as CpG islands.
    # Mean pooling makes the penalty proportional to the repetitive span.
    # All cyclic phases are included, so shifting a repeat does not evade it.
    motif("C" * 10, -8.0, pool="mean")
    motif("G" * 10, -8.0, pool="mean")
    for unit, copies, coefficient in (("CG", 6, -14.0),
                                       ("GGC", 5, -14.0),
                                       ("GCC", 5, -14.0)):
        for phase in range(len(unit)):
            rotation = unit[phase:] + unit[:phase]
            motif(rotation * copies, coefficient, pool="mean")

    # Alu repeats can be GC/CpG-rich without marking a Pol-II promoter.
    # Two relatively long signatures provide a modest, bounded penalty.
    # An Alu-containing real promoter can still win through other evidence.
    both_strands("GTAATCCCAGCACTTTGGGAGGC", -0.65, tolerance=2.5)
    both_strands("GAGGCCGAGGCGGGCGGATCAC", -0.65, tolerance=2.5)

    positive = classes.index("promoter")
    V = np.zeros((2, len(filters)), dtype=np.float32)
    V[positive] = np.asarray(coefficients, dtype=np.float32)
    b = np.zeros(2, dtype=np.float32)
    # A fixed heuristic decision threshold. This offset does not affect AUROC.
    b[positive] = -2.7
    return {"filters": filters, "V": V, "b": b}
