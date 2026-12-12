"""Hand-written sequence rules for human promoters; no learned parameters."""

import numpy as np


def build(features, classes):
    if list(classes) != ["no_promoter", "promoter"]:
        raise ValueError("Expected no_promoter, promoter class order")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="mean"):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64),
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    # GC-rich, unmethylated CpG islands characterize many human promoters.
    # A CG dinucleotide contributes exactly one after the ReLU conjunction.
    gc = [[0.0, 1.0, 1.0, 0.0]]
    cpg = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    add(gc, 0.0, 10.0, 0, 300)
    add(cpg, -1.0, 30.0, 0, 299)

    # A modest extra emphasis on the neighborhood surrounding the TSS.
    add(gc, 0.0, 2.0, 10, 100)
    add(cpg, -1.0, 6.0, 10, 99)

    # Promoter composition often peaks near initiation and the first exon.
    # Contrasts cancel on uniformly GC-rich or uniformly CpG-rich sequence.
    add(gc, 0.0, 2.0, 30, 150)
    add(gc, 0.0, -2.0, 180, 300)
    add(cpg, -1.0, 6.0, 30, 149)
    add(cpg, -1.0, -6.0, 180, 299)
    # The transcribed orientation allows a downstream G-versus-C contrast,
    # a sequence correlate of the G skew seen at many CpG-island promoters.
    add([[0.0, 0.0, 1.0, 0.0]], 0.0, 2.0, 50, 250)
    add([[0.0, 1.0, 0.0, 0.0]], 0.0, -2.0, 50, 250)

    # Consensus hits are soft conjunctions: at most one mismatch for long
    # motifs, exact matches for short GC boxes and CCAAT boxes.
    alphabet = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "W": "AT", "B": "CGT", "N": "ACGT",
    }

    def motif(consensus, threshold, coefficient, start, end):
        weight = [[float(base in iupac[code]) for base in alphabet]
                  for code in consensus]
        add(weight, -threshold, coefficient, start, end, pool="max")

    # The TATA box lies about 30 bases before initiation, at position ~20.
    motif("TATAWAWR", 6.5, 1.0, 12, 29)
    # Inr: the A at motif offset 3 lies near the annotated TSS at 50.
    motif("BBCABW", 5.5, 0.6, 44, 51)
    # Proximal promoter binding sites, including both strands where relevant.
    motif("GGGCGG", 5.5, 0.9, 0, 71)
    motif("CCGCCC", 5.5, 0.9, 0, 71)
    motif("CCGGAARY", 6.5, 0.35, 0, 81)
    motif("RYTTCCGG", 6.5, 0.35, 0, 81)
    motif("YGCGCAYGCGCR", 10.5, 0.6, 0, 91)
    motif("TGACGTCA", 6.5, 0.5, 0, 81)
    motif("CCAAT", 4.0, 0.4, 0, 26)
    motif("ATTGG", 4.0, 0.4, 0, 26)

    # First exons can end within this window; a sense-strand splice donor
    # downstream of initiation is supporting evidence for gene architecture.
    iupac["M"] = "AC"
    motif("MAGGTRAGT", 7.5, 0.8, 70, 292)
    # G-quadruplex-compatible G tracts are enriched downstream of many TSSs.
    # These four fixed layouts represent short loops without claiming that
    # sequence alone establishes quadruplex folding or chromatin state.
    for loop_length in (1, 2, 3, 4):
        consensus = ("N" * loop_length).join(["GGG"] * 4)
        motif(consensus, len(consensus) - 1.5, 0.2, 50, 181)

    # GC-rich interspersed repeats can otherwise masquerade as CpG islands.
    # These conserved Alu fragments are evaluated in both orientations.
    complement = str.maketrans("ACGT", "TGCA")
    for consensus in ("GTAATCCCAGCACTTT", "GAGGTTGCAGTGAGCC"):
        for oriented in (consensus, consensus.translate(complement)[::-1]):
            motif(oriented, len(oriented) - 3.5, -0.4, 0, 301 - len(oriented))
    for consensus in ("GGCCGGGCGCGGTGGC", "GATCACCTGAGGTCAG",
                      "GTAGTCCCAGCTACTC", "GATCGCGCCACTGCAC"):
        for oriented in (consensus, consensus.translate(complement)[::-1]):
            motif(oriented, len(oriented) - 3.5, -0.2, 0, 301 - len(oriented))
    # Discount long AT-rich low-complexity tracts. G/C tracts are retained
    # as potentially informative features of GC-rich promoter sequence.
    for base in "AT":
        motif(base * 16, 12.0, -0.15, 0, 285)

    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1, :] = coefficients
    return {"filters": filters, "V": v, "b": np.array([0.0, -6.8])}
