import numpy as np


# Each design is specified by hand. Development evaluation selects a design;
# it never estimates parameters or changes a numerical constant.
DESIGN = "gc_repeat_extended"

IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT",
    "S": "CG", "W": "AT", "K": "GT", "M": "AC", "B": "CGT",
    "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}

# Consensus, contribution, allowable loss from the ideal log-odds score.
# Related motifs represent different TF families rather than separate genes.
MOTIFS = (
    ("TGASTCA", 0.65, 4.0),       # AP-1
    ("TGACGTCA", 0.40, 4.5),      # CREB / ATF
    ("CCGGAWGT", 0.45, 5.0),      # ETS
    ("RRGGAAGT", 0.30, 5.0),      # SPI / ETS
    ("TGTGGT", 0.25, 3.5),        # RUNX
    ("RTTGCGYAAY", 0.40, 6.0),    # C/EBP
    ("WGATAR", 0.30, 3.5),        # GATA
    ("CAGATG", 0.25, 3.5),        # TAL / bHLH
    ("CAGCTG", 0.25, 3.5),        # myogenic bHLH
    ("CACGTG", 0.30, 3.5),        # USF / MYC / MAX
    ("YTAWWWWTAR", 0.30, 5.0),    # MEF2
    ("CATTCC", 0.30, 3.5),        # TEAD
    ("CATTGTT", 0.30, 4.0),       # SOX
    ("ATGCAAAT", 0.35, 4.5),      # POU / OCT
    ("AGGTCANAGGTCA", 0.40, 7.0), # nuclear receptor DR1
    ("TRTTTRY", 0.20, 3.5),       # FOX
    ("GGGRNNYYCC", 0.35, 5.5),    # NF-kappaB
    ("TTCNNNGAA", 0.30, 4.0),     # STAT
    ("GTCTAGAC", 0.25, 5.0),      # SMAD
    ("GGGCGG", 0.30, 3.5),        # SP / KLF
    ("GCGCATGCGC", 0.30, 6.0),    # NRF1
    ("CCAAT", 0.20, 3.0),         # NF-Y
    ("GCCATNTT", 0.25, 4.5),      # YY1
    ("GACCACCCA", 0.25, 5.5),     # GLI / ZIC
    ("SCTTTGWW", 0.20, 4.0),      # TCF / LEF
    ("TTGGCNNNNNGCCAA", 0.30, 6.0), # NFI
)

# Alu fragments can be GC-rich without representing an active enhancer.
REPEATS = (
    "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCC",
    "GAGGCCGAGGCGGGCGGATCACCTGAGGTC",
    "GAGACCAGCCTGGCCAACATGGTGAAACCC",
    "GAGACAGAGTCTCGCTCTGTCGCCCAGGCT",
)

EXTRA_ALU = (
    "CCTGTAATCCCAGCACTTTGGGAGGC",
    "CCTGTAATCCCAGCTACTCGGGAGGC",
    "GAGGCAGGAGAATCGCTTGAACCCGG",
    "GCAGTGAGCCGAGATCGCGCCACTGCA",
)

SIMPLE_REPEATS = (
    "A" * 16,
    "C" * 16,
    "CA" * 8,
    "GA" * 8,
    "CAG" * 6,
    "CCG" * 6,
    "CG" * 8,
    "AT" * 8,
)

# GC and CpG coefficients are split equally between the full window and its
# central half. Motif coefficients are on a perfect-match scale of one.
DESIGNS = {
    "composition": (4.0, 30.0, 0.0, 0.0, "max", 0),
    "motifs": (4.0, 30.0, 1.0, 0.0, "max", 0),
    "repeats": (4.0, 30.0, 1.0, 1.0, "max", 0),
    "cpg": (0.0, 60.0, 1.0, 1.0, "max", 0),
    "gc": (8.0, 0.0, 1.0, 1.0, "max", 0),
    "counts": (4.0, 30.0, 1.0, 1.0, "mean", 0),
    "central": (4.0, 30.0, 1.0, 1.0, "max", 100),
    "central_counts": (4.0, 30.0, 1.0, 1.0, "mean", 100),
    "cpg_counts": (0.0, 60.0, 1.0, 1.0, "mean", 100),
    "gc_counts": (8.0, 0.0, 1.0, 1.0, "mean", 100),
    "gc_repeats": (8.0, 0.0, 0.0, 1.0, "max", 0),
    "gc_central": (8.0, 0.0, 1.0, 1.0, "max", 100),
    "gc_local": (8.0, 0.0, 0.0, 1.0, "max", 0),
    "gc_repeat_extended": (8.0, 0.0, 0.0, 1.0, "max", 0),
    "gc_local_repeat_extended": (8.0, 0.0, 0.0, 1.0, "max", 0),
    "gc_uniform": (8.0, 0.0, 0.0, 1.0, "max", 0),
    "gc_uniform_repeat_extended": (8.0, 0.0, 0.0, 1.0, "max", 0),
}


def _motif_weight(consensus):
    """A hand-specified probability model, with no empirical motif fitting."""
    rows = []
    for symbol in consensus:
        allowed = IUPAC[symbol]
        n = len(allowed)
        if n == 4:
            rows.append([0.0] * 4)
        else:
            # Four percent background error per disallowed nucleotide.
            p_match = (1.0 - 0.04 * (4 - n)) / n
            rows.append([np.log2(4.0 * (p_match if b in allowed else 0.04))
                         for b in "ACGT"])
    return np.asarray(rows, dtype=np.float64)


def build(features, classes):
    """Construct fixed sequence-composition and TF-recognition filters."""
    gc, cpg, motif_scale, repeat_scale, pool, margin = DESIGNS[DESIGN]
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pooling="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append({"weight": weight, "bias": float(bias), "pool": pooling,
                        "start": int(start),
                        "end": int(401 - len(weight) if end is None else end)})
        coefficients.append(float(coefficient))

    if gc:
        local = DESIGN in ("gc_local", "gc_local_repeat_extended")
        uniform = DESIGN in ("gc_uniform", "gc_uniform_repeat_extended")
        if uniform:
            add([[0, 1, 1, 0]], 0, gc)
        else:
            add([[0, 1, 1, 0]], 0, gc / 4 if local else gc / 2)
            add([[0, 1, 1, 0]], 0, gc / 2, start=100, end=300)
            if local:
                add([[0, 1, 1, 0]], 0, gc / 4, start=150, end=250)
    if cpg:
        add([[0, 1, 0, 0], [0, 0, 1, 0]], -1, cpg / 2)
        add([[0, 1, 0, 0], [0, 0, 1, 0]], -1, cpg / 2,
            start=100, end=299)

    if motif_scale:
        for consensus, contribution, tolerance in MOTIFS:
            weight = _motif_weight(consensus)
            ideal = weight.max(axis=1).sum()
            bias = -(ideal - tolerance)
            coefficient = motif_scale * contribution / tolerance
            if pool == "mean":
                # Convert a positional mean into matches per 200 bp. This
                # keeps the biological interpretation constant across spans.
                coefficient *= 200.0
            end = 401 - len(weight) - margin
            add(weight, bias, coefficient, pool, margin, end)
            reverse = weight[::-1, ::-1]
            if not np.array_equal(weight, reverse):
                add(reverse, bias, coefficient, pool, margin, end)

    if repeat_scale:
        for consensus in REPEATS:
            weight = np.array([[float(base == wanted) for base in "ACGT"]
                               for wanted in consensus])
            # Close consensus matches indicate repeat origin; tolerate up to
            # five substitutions in these approximately 30-base fragments.
            bias = -(len(consensus) - 6.0)
            coefficient = -0.8 * repeat_scale / 6.0
            add(weight, bias, coefficient, "max")
            add(weight[::-1, ::-1], bias, coefficient, "max")

    if DESIGN in ("gc_repeat_extended", "gc_local_repeat_extended",
                  "gc_uniform_repeat_extended"):
        for consensus in EXTRA_ALU:
            weight = np.array([[float(base == wanted) for base in "ACGT"]
                               for wanted in consensus])
            add(weight, -(len(consensus) - 5.0), -0.4 / 5.0, "max")
            add(weight[::-1, ::-1], -(len(consensus) - 5.0), -0.4 / 5.0, "max")
        for consensus in SIMPLE_REPEATS:
            weight = np.array([[float(base == wanted) for base in "ACGT"]
                               for wanted in consensus])
            bias = -(len(consensus) - 3.0)
            add(weight, bias, -0.6 / 3.0, "max")
            reverse = weight[::-1, ::-1]
            if not np.array_equal(weight, reverse):
                add(reverse, bias, -0.6 / 3.0, "max")

    V = np.zeros((len(classes), len(filters)), dtype=np.float64)
    V[classes.index("enhancer")] = coefficients
    b = np.zeros(len(classes), dtype=np.float64)
    # A fixed reference composition and a modest background motif allowance.
    b[classes.index("enhancer")] = -(0.42 * gc + 0.025 * cpg +
                                      (2.0 if motif_scale else 0.0))
    return {"filters": filters, "V": V, "b": b}
