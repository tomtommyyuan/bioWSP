"""Hand-specified sequence features for human promoters without a TATA box.

All coefficients and motif templates are biological heuristics.  This module
does not load examples, estimate parameters, or perform any optimization.
"""

import numpy as np


def build(features, classes):
    if list(classes) != ['no_promoter', 'promoter']:
        raise ValueError('Expected no_promoter, promoter class order')

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start=0, end=None, pool='mean'):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 301 - len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        coefficients.append(float(coefficient))

    alphabet = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T',
                'R': 'AG', 'Y': 'CT', 'W': 'AT', 'S': 'CG',
                'B': 'CGT', 'V': 'ACG', 'N': 'ACGT'}

    def motif(pattern, coefficient, start=0, end=None,
              tolerance=0.0, pool='max'):
        matrix = [[float(base in alphabet[letter]) for base in 'ACGT']
                  for letter in pattern]
        add(matrix, -(len(pattern) - 1 - tolerance), coefficient,
            start, end, pool)

    # A CpG island typically combines high GC content with escape from the
    # strong CpG depletion of methylated bulk human genomic DNA.  The first
    # 80 bases cover both possible TSS positions; the full window measures
    # the broader promoter-associated island.
    motif('S', 3.0, pool='mean')
    motif('S', 2.0, end=80, pool='mean')
    motif('CG', 24.0, pool='mean')
    motif('CG', 14.0, end=79, pool='mean')

    # GpC supplies a modest local-composition correction: a CpG-rich island
    # should rank above equally GC-rich DNA with depleted CpG dinucleotides.
    motif('GC', -3.0, pool='mean')
    motif('GC', -2.0, end=79, pool='mean')

    # Soft occupancy of GC-rich 32-base segments, with a 50% GC hinge.
    # These retain information about the island's spatial continuity.
    add([[0, 1, 1, 0]] * 32, -16.0, 0.04)
    add([[0, 1, 1, 0]] * 32, -16.0, 0.06, end=49)

    # Mammalian initiation favors a pyrimidine/purine step.  On the plus
    # strand that step starts at 48; on the minus strand its reverse
    # complement starts at 10.  CA is the characteristic initiator step.
    motif('YR', 0.20, start=48, end=49)
    motif('YR', 0.20, start=10, end=11)
    motif('CA', 0.35, start=48, end=49)
    motif('TG', 0.35, start=10, end=11)

    # The human BBCABW initiator consensus places its A at the TSS.  Its
    # context is a weak signal in dispersed, CpG-island promoters, so its
    # contribution is modest.
    motif('BBCABW', 0.20, start=46, end=47, tolerance=1.0)
    motif('WVTGVV', 0.20, start=8, end=9, tolerance=1.0)

    # Binding sites associated with constitutive, TATA-less initiation.
    # Both orientations are represented; palindromes need only one filter.
    complement = str.maketrans('ACGTRYWSBN', 'TGCAYRWSVN')

    def paired(pattern, coefficient, tolerance=0.0, region_end=150):
        reverse = pattern.translate(complement)[::-1]
        motif(pattern, coefficient, end=region_end - len(pattern) + 1,
              tolerance=tolerance)
        if reverse != pattern:
            motif(reverse, coefficient, end=region_end - len(pattern) + 1,
                  tolerance=tolerance)

    paired('GGGCGG', 0.30)                  # SP1 / GC box.
    paired('CCGGAAG', 0.30, tolerance=0.5)  # ETS family.
    paired('GCGCATGCGC', 0.35, tolerance=1.0)  # NRF1.
    paired('TGACGTCA', 0.25, tolerance=1.0)    # CREB / ATF.
    paired('TTTSSCGC', 0.20, tolerance=0.5)    # E2F.
    paired('GCCATNTT', 0.20, tolerance=0.5)   # YY1.
    motif('CCAAT', 0.20, end=35)             # NF-Y, plus upstream.
    motif('ATTGG', 0.20, start=40, end=146)   # NF-Y, minus upstream.

    # Alu repeats can retain CpGs without being promoter islands.  Long
    # consensus fragments, allowing two substitutions, distinguish this
    # confounder without penalizing short GC boxes shared with promoters.
    paired('GGCCGGGCGCGGTGGCTCAC', -0.35, tolerance=2.0, region_end=300)
    paired('TGTAATCCCAGCACTTTGGG', -0.35, tolerance=2.0, region_end=300)
    paired('GGAGGTTGCAGTGAGCCGAG', -0.35, tolerance=2.0, region_end=300)

    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1] = coefficients
    return {'filters': filters, 'V': v,
            'b': np.array([0.0, -3.5], dtype=np.float64)}
