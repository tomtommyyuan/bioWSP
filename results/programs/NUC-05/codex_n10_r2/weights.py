"""Hand-written sequence features for human TATA-less promoters."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias=0.0, coefficient=1.0, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=float)
        if end is None:
            end = 301 - len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    # CpG islands combine GC enrichment with retention of unmethylated CpGs.
    # Exact dinucleotide recognition: only the complete pair survives ReLU.
    add([[0, 1, 1, 0]], coefficient=4.0)
    add([[0, 1, 0, 0], [0, 0, 1, 0]], bias=-1, coefficient=12.0)
    # Both strand conventions place the annotated core promoter in the first
    # sixty bases. Give this neighborhood extra weight without assuming strand.
    add([[0, 1, 1, 0]], coefficient=2.0, end=80)
    add([[0, 1, 0, 0], [0, 0, 1, 0]], bias=-1, coefficient=6.0, end=79)

    def motif(sequence, coefficient, allowance, start=0, end=None):
        weight = np.zeros((len(sequence), 4), dtype=float)
        codes = {"A": "A", "C": "C", "G": "G", "T": "T",
                 "S": "CG", "Y": "CT", "R": "AG", "W": "AT", "N": ""}
        constrained = 0
        for j, base in enumerate(sequence):
            if codes[base]:
                constrained += 1
            for allowed in codes[base]:
                weight[j, "ACGT".index(allowed)] = 1.0 / allowance
        add(weight, bias=1.0 - constrained / allowance,
            coefficient=coefficient, pool="max", start=start, end=end)

    # Alu repeats can mimic the base composition of a CpG island. Recognize
    # conserved fragments, allowing a few substitutions, in either orientation.
    complement = str.maketrans("ACGTSYRWN", "TGCASRYWN")
    for sequence in ("GGCGCGGTGGCTCACGCCTGTAATCCC",
                     "GAGGCCGAGGCGGGCGGATCAC",
                     "GGGAGGCTGAGGCAGGAGAATCG",
                     "GAGGTTGCAGTGAGCCGAGAT"):
        for oriented in (sequence, sequence.translate(complement)[::-1]):
            # Two hinges give the same penalty to exact matches and matches
            # with up to two substitutions, then taper to zero at six.
            motif(oriented, coefficient=-0.9, allowance=6.0)
            motif(oriented, coefficient=0.3, allowance=2.0)

    # Less CpG-dense conserved Alu fragments supplement the GC-rich fragments
    # above, with a smaller penalty because their composition is less unusual.
    for sequence in ("CTGAGGTCAGGAGTTCGAGACC", "ACTGCACTCCAGCCTGGGCGAC"):
        for oriented in (sequence, sequence.translate(complement)[::-1]):
            motif(oriented, coefficient=-0.6, allowance=6.0)
            motif(oriented, coefficient=0.2, allowance=2.0)

    # Initiation favors a pyrimidine/purine step. The two possible TSS positions
    # are known from the benchmark's genomic-window convention.
    motif("YR", coefficient=0.6, allowance=1.0, start=48, end=49)
    motif("YR", coefficient=0.6, allowance=1.0, start=10, end=11)
    motif("YYANWYY", coefficient=0.4, allowance=2.0, start=47, end=48)
    motif("YYANWYY".translate(complement)[::-1], coefficient=0.4,
          allowance=2.0, start=6, end=7)

    v = np.zeros((2, len(filters)), dtype=float)
    b = np.zeros(2, dtype=float)
    promoter = list(classes).index("promoter")
    v[promoter] = coefficients
    b[promoter] = -3.6
    return dict(filters=filters, V=v, b=b)
