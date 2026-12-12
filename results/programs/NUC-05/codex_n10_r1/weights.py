"""Hand-written sequence features for human TATA-less promoters."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=float)
        if end is None:
            end = 301 - len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    # CpG-island promoters retain unmethylated CpGs; genomic background is
    # generally depleted of this dinucleotide. All coefficients are manual.
    add([[0, 1, 1, 0]], 0, 2.0)
    add([[0, 1, 0, 0], [0, 0, 1, 0]], -1, 6.0)
    # The annotated TSS is always within the first 50 bases on either strand.
    add([[0, 1, 1, 0]], 0, 4.0, start=0, end=100)
    add([[0, 1, 0, 0], [0, 0, 1, 0]], -1, 10.0,
        start=0, end=99)

    # Broad GC enrichment is more convincing than a single short GC tract.
    add(np.tile([0, 1 / 32, 1 / 32, 0], (32, 1)), -0.5, 2.0)

    alphabet = {"A": "A", "C": "C", "G": "G", "T": "T",
                "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
                "K": "GT", "M": "AC", "N": "ACGT"}
    complement = str.maketrans("ACGTRYSWKMN", "TGCAYRSWMKN")

    def motif(pattern, coefficient, mismatches=0, pool="max", start=0,
              end=None):
        matrix = [[float(base in alphabet[code]) for base in "ACGT"]
                  for code in pattern]
        add(matrix, -(len(pattern) - mismatches - 1), coefficient,
            pool=pool, start=start, end=end)

    # Weak evidence from common ubiquitous promoter transcription factors.
    # Both orientations are used because inputs retain the genomic strand.
    for pattern, coefficient in [("GGGCGG", 0.20), ("GGGCGGG", 0.12),
                                 ("CCAAT", 0.10), ("CCGGAAG", 0.12),
                                 ("TGACGTCA", 0.12), ("CACGTG", 0.10),
                                 ("GCGCATGCGC", 0.10)]:
        motif(pattern, coefficient)
        rc = pattern.translate(complement)[::-1]
        if rc != pattern:
            motif(rc, coefficient)

    # Initiator: YYANWYY, with its A at the annotated TSS. A single mismatch
    # allows weak variants of this intrinsically degenerate motif.
    motif("YYANWYY", 0.20, mismatches=1, start=47, end=48)
    motif("RRWNTRR", 0.20, mismatches=1, start=6, end=7)
    # TCT initiation is an alternative used by many ribosomal protein genes.
    motif("YYCTTTYY", 0.40, mismatches=1, start=47, end=48)
    motif("RRAAAGRR", 0.40, mismatches=1, start=5, end=6)

    # The YR initiation boundary is tied to the annotated TSS, rather than
    # an arbitrary occurrence elsewhere in the genomic window. CA (and its
    # reverse complement TG) is the strongest common initiator dinucleotide.
    motif("YR", 0.40, start=48, end=49)
    motif("YR", 0.40, start=10, end=11)
    motif("CA", 0.25, start=48, end=49)
    motif("TG", 0.25, start=10, end=11)

    # Methylated CpGs tend to deaminate into TpG/CpA over evolutionary time.
    # Their abundance is weak counterevidence to an unmethylated CpG island.
    motif("CA", -3.0, pool="mean")
    motif("TG", -3.0, pool="mean")

    # A short GC-rich core can mark a promoter at the edge of a CpG island.
    add(np.tile([0, 1 / 32, 1 / 32, 0], (32, 1)), -0.625, 1.0,
        pool="max", start=0, end=69)

    # Diminishing returns for very GC-rich tracts: high GC without retained
    # CpGs can also arise in repeats or coding sequence.
    add(np.tile([0, 1 / 32, 1 / 32, 0], (32, 1)), -0.625, -2.0)
    add(np.tile([0, 1 / 32, 1 / 32, 0], (32, 1)), -0.625, -4.0,
        start=0, end=69)

    v = np.zeros((2, len(filters)), dtype=float)
    b = np.zeros(2, dtype=float)
    positive = list(classes).index("promoter")
    v[positive] = coefficients
    b[positive] = -3.6
    return {"filters": filters, "V": v, "b": b}
