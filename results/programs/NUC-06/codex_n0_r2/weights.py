"""Fixed, hand-specified sequence features for human candidate enhancers.

There is no estimation, training, file access, or randomness in build().
The constants encode composition priors and recognizable TF motif families.
"""

import numpy as np


_BASES = "ACGT"
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}


def build(features, classes):
    """Return a 63-filter CNN; all parameters follow fixed biological rules."""
    if len(classes) != 2 or set(classes) != {"no_enhancer", "enhancer"}:
        raise ValueError("Expected the no_enhancer and enhancer classes")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="max", region=(0, 400)):
        weight = np.asarray(weight, dtype=np.float64)
        start, stop = region
        end = stop - len(weight) + 1
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def encode(pattern, budget=1.0):
        # A perfect site has activation 1. An incorrect uppercase position
        # costs 1/budget; an incorrect lowercase flank costs 0.35/budget.
        # N is unconstrained. ReLU discards sites outside the mismatch budget.
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        total = 0.0
        for j, symbol in enumerate(pattern):
            allowed = _IUPAC[symbol.upper()]
            if len(allowed) == 4:
                continue
            importance = 0.35 if symbol.islower() else 1.0
            for base in allowed:
                weight[j, _BASES.index(base)] = importance / budget
            total += importance
        return weight, 1.0 - total / budget

    def motif(pattern, coefficient, budget=1.0, pool="max"):
        weight, bias = encode(pattern, budget)
        # Both genomic orientations have identical coefficients. A palindrome
        # is added only once, so it does not receive an accidental extra vote.
        reverse = weight[::-1, ::-1].copy()
        add(weight, bias, coefficient, pool)
        if not np.array_equal(weight, reverse):
            add(reverse, bias, coefficient, pool)

    # Broad GC enrichment is useful for both proximal and distal elements.
    # A modest extra central term allows for an element surrounded by flanks.
    gc = [[0.0, 1.0, 1.0, 0.0]]
    add(gc, 0.0, 6.0, "mean")
    add(gc, 0.0, 2.0, "mean", (75, 325))

    # Exact dinucleotide frequencies, with a smaller independent CpG signal.
    cpg, cpg_bias = encode("CG")
    add(cpg, cpg_bias, 4.0, "mean")
    add(cpg, cpg_bias, 2.0, "mean", (75, 325))
    ta, ta_bias = encode("TA")
    add(ta, ta_bias, -1.5, "mean")

    # Long stretches using only two bases are a general low-complexity cue.
    # These six filters cover all base pairs, including homopolymers and
    # dinucleotide repeats. Mean pooling makes the penalty track tract length.
    for alphabet in ("W", "S", "M", "K", "R", "Y"):
        weight, bias = encode(alphabet * 16)
        add(weight, bias, -4.0, "mean")

    # Alu repeats can otherwise look convincing through their GC content.
    # Two familiar consensus anchors tolerate a few substitutions. The
    # penalties are finite because repeat-derived enhancers also exist.
    motif("GGCTCACGCCTGTAATCCCAGCACTTTGGGAG", -0.55, budget=6.0)
    motif("ATCACCTGAGGTCAGGAGTTCGAGACCAGCCT", -0.55, budget=6.0)

    # Hand-chosen consensus approximations, not database PWMs. Lowercase
    # positions are less constrained flanks; IUPAC alternatives are equipotent.
    # A variety of families is preferable to assuming one tissue or lineage.
    specifications = (
        # family       consensus          vote   mismatch budget
        ("AP1",        "TGASTCA",          0.55, 1.0),
        ("CREB",       "TGACGTCA",         0.25, 1.0),
        ("ETS",        "ccGGAAgt",         0.32, 1.0),
        ("SPI1",       "rrGGAAgt",         0.28, 1.0),
        ("SP1",        "gGGGCGGg",         0.24, 1.0),
        ("KLF",        "cCACCC",           0.15, 1.0),
        ("GATA",       "WGATAR",           0.18, 1.0),
        ("RUNX",       "tTGTGGT",          0.24, 1.0),
        ("TEAD",       "aCATTCC",          0.24, 1.0),
        ("CEBP",       "rTTGCGYAay",       0.28, 1.0),
        ("FOX",        "TRTTTRY",          0.10, 1.0),
        ("SOX",        "CWTTGTT",          0.20, 1.0),
        ("POU",        "ATGCAAAT",         0.25, 1.3),
        ("NFKB",       "GGGRNNYYCC",       0.25, 1.5),
        ("STAT",       "TTCNNNGAA",        0.22, 1.0),
        ("IRF",        "GAAANNGAAA",       0.20, 1.5),
        ("NR_DR1",     "RGGTCANRGGTCA",    0.20, 2.0),
        ("MEF2",       "YTAWWWWTAR",       0.18, 1.0),
        ("TFAP2",      "GCCNNNGGC",        0.25, 1.0),
        ("MYC_USF",    "CACGTG",           0.22, 1.0),
        ("MYOD",       "CAGCTG",           0.16, 1.0),
        ("SMAD",       "GTCTAGAC",         0.15, 1.3),
        ("RFX",        "GTNRCCNNRGYAAC",   0.15, 2.0),
        ("NFY",        "yCCAAT",           0.10, 1.0),
        ("GRHL",       "AACCGGTT",         0.20, 1.4),
        ("YY1",        "cGCCATnTT",        0.15, 1.0),
        ("TCF_LEF",    "sCTTTGAT",         0.18, 1.0),
        ("NR_HALF",    "RGGTCA",           0.10, 1.0),
    )
    for _family, pattern, coefficient, budget in specifications:
        motif(pattern, coefficient, budget)

    # In addition to the strongest AP1 site, give a small vote to each exact
    # AP1 occurrence. This uses mean pooling times the number of valid starts.
    motif("TGASTCA", 0.10 * (401 - 7), pool="mean")

    # The intercept is a rough prior, not a calibrated probability threshold;
    # changing it would not change AUROC. Class names determine output order.
    V = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = classes.index("enhancer")
    V[positive] = coefficients
    b[positive] = -4.30
    return {"filters": filters, "V": V, "b": b}
