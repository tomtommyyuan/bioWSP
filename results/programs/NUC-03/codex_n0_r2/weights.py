"""Hand-specified human promoter features; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    if list(classes) != ["no_promoter", "promoter"]:
        raise ValueError("Expected classes no_promoter, promoter, in that order")

    filters = []
    coefficients = []
    intercept = -3.0
    alphabet = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
        "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
        "H": "ACT", "V": "ACG", "N": "ACGT",
    }
    complement = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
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

    def motif(pattern, coefficient, start=0, end=None, slack=1.5,
              importance=None, pool="max"):
        # A perfect match activates by one. Each mismatch removes its
        # position's importance / slack; ReLU discards weaker matches.
        # N positions carry no information, including for an unknown input base.
        if importance is None:
            importance = [0.0 if base == "N" else 1.0 for base in pattern]
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        for j, base in enumerate(pattern):
            for nucleotide in iupac[base]:
                weight[j, alphabet.index(nucleotide)] = importance[j] / slack
        add(weight, 1.0 - sum(importance) / slack, coefficient,
            pool, start, end)

    def both_strands(pattern, coefficient, start=0, end=None, slack=1.5):
        motif(pattern, coefficient, start, end, slack)
        reverse = pattern.translate(complement)[::-1]
        if reverse != pattern:
            motif(reverse, coefficient, start, end, slack)

    # Broad composition: CpG islands usually extend through the first exon.
    # Whole-window evidence dominates; proximity to the TSS adds some weight.
    gc = [[0.0, 1.0, 1.0, 0.0]]
    add(gc, 0.0, 2.8)
    add(gc, 0.0, 0.5, start=0, end=125)

    # Local GC enrichment, with diminishing benefit for extreme GC tracts.
    local_gc = np.tile(np.asarray(gc) / 24.0, (24, 1))
    add(local_gc, -0.55, 2.0)
    add(local_gc, -0.80, -4.0)

    # Exact dinucleotide indicators: ReLU(I_C + I_G - 1).
    cpg = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    add(cpg, -1.0, 40.0)
    add(cpg, -1.0, 8.0, start=0, end=90)
    add(cpg, -1.0, 14.0, start=35, end=150)

    # A small composition correction rewards CpG enrichment beyond generic
    # G/C abundance. GpC is an unaffected comparison dinucleotide, not an
    # estimate of an observed/expected ratio.
    gpc = [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    add(gpc, -1.0, -4.0)

    # Weak downstream G-versus-C skew on the transcription-oriented strand.
    # The +1 bias keeps this signed feature out of ReLU's clipped region.
    add([[0.0, -1.0, 1.0, 0.0]], 1.0, 0.6, start=60, end=250)
    intercept -= 0.6

    # TATA starts roughly 30 bases before the TSS at position 50. The two
    # nested pools give the appropriate location greater weight. Core TATA
    # mismatches eliminate the activation; peripheral changes are tolerated.
    tata_importance = [1.4, 1.4, 1.4, 1.4, 0.7, 1.0, 0.7, 0.5]
    motif("TATAWAAR", 2.1, 16, 27, 1.4, tata_importance)
    motif("TATAWAAR", 0.65, 9, 34, 1.4, tata_importance)

    # Initiator: the A in YYANWYY is aligned close to the annotated TSS.
    motif("YYANWYY", 0.4, 47, 51, 1.5,
          [0.6, 0.8, 1.5, 0.0, 0.5, 0.6, 0.6])

    # Supplemental promoter-associated binding sites. These deliberately
    # have much less influence than CpG abundance or a correctly placed TATA.
    # Binding sites can occur on either strand; palindromes are counted once.
    both_strands("GGGCGG", 0.30, 0, 120, 1.5)       # SP1 / GC box
    both_strands("GGGTGGG", 0.16, 0, 100, 1.5)      # KLF / GT box
    both_strands("CCGGAAGT", 0.35, 0, 110, 2.0)     # ETS / GABP
    both_strands("GCGCATGCGC", 0.45, 0, 120, 2.5)   # NRF1
    both_strands("TTTSSCGC", 0.25, 0, 100, 2.0)     # E2F
    both_strands("TGACGTCA", 0.30, 0, 110, 1.5)     # CRE
    both_strands("CCAAT", 0.15, 0, 25, 1.0)         # proximal NF-Y
    both_strands("CGCCATNTT", 0.25, 30, 85, 2.0)    # YY1 near initiation

    # Alu repeats can be rich in both GC and CpG without being Pol II
    # promoters. Two manually specified conserved segments provide a modest
    # correction in either orientation; they are not hard exclusion rules.
    both_strands("GCCTGTAATCCCAGC", -1.8, slack=3.5)
    both_strands("GAGGTCAGGAGTTCGAGACC", -0.9, slack=4.0)

    # Mean pooling makes the correction grow with repeat coverage. An exact
    # word has activation one; a single mismatch gives zero (slack = 1).
    motif("CCCCCCCCCC", -3.0, slack=1.0, pool="mean")
    motif("GGGGGGGGGG", -3.0, slack=1.0, pool="mean")
    motif("CGCGCGCGCG", -64.0, slack=1.0, pool="mean")
    motif("ATATATATATAT", -0.7, slack=1.0)

    # Symmetric logits have precisely the intended signed score difference.
    coefficients = np.asarray(coefficients, dtype=np.float64)
    return {
        "filters": filters,
        "V": np.stack((-0.5 * coefficients, 0.5 * coefficients)),
        "b": np.asarray([-0.5 * intercept, 0.5 * intercept]),
    }
