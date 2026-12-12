"""Hand-written sequence features; no learning, files, or random state.

The candidate designs and their coefficients were specified before scoring.
MODEL selects which biological hypotheses are included, not fitted weights.
"""

import numpy as np


MODEL = "global_full"

_DENSITY_MODELS = {"full_density", "global_density", "core_density"}
_GLOBAL_MODELS = {"global_full", "global_density"}
_CORE_MODELS = {"core_full", "core_density"}
_REGULATORY_MODELS = {
    "full", "full_density", "global_full", "global_density", "focal_full",
    "core_full", "core_density",
}
_CORE_FAMILIES = {
    "AP-1", "CREB/ATF", "ETS", "RUNX", "GATA", "C/EBP",
    "MYC/USF E-box", "TEAD", "SP/KLF GC-box", "NF-kappaB",
}

_BASES = "ACGT"
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}

# Consensus, contribution of a perfect match, descriptive TF family.
# Related TFs share a feature rather than receiving one feature per protein.
_MOTIFS = (
    ("TGASTCA", 0.55, "AP-1"),
    ("TGACGTCA", 0.30, "CREB/ATF"),
    ("RCCGGAAGY", 0.38, "ETS"),
    ("AGAGGAAGTG", 0.28, "PU.1/SPI"),
    ("TGTGGT", 0.25, "RUNX"),
    ("WGATAR", 0.25, "GATA"),
    ("RTTGCGYAAY", 0.32, "C/EBP"),
    ("CACGTG", 0.25, "MYC/USF E-box"),
    ("CAGCTG", 0.20, "MYOD E-box"),
    ("CATTCC", 0.30, "TEAD"),
    ("GGGCGG", 0.20, "SP/KLF GC-box"),
    ("GGGGCGGGG", 0.18, "extended SP/KLF"),
    ("GGGRNNYYCC", 0.28, "NF-kappaB"),
    ("GAAANNGAAA", 0.25, "IRF"),
    ("TTCNNNGAA", 0.25, "STAT"),
    ("AGGTCA", 0.20, "nuclear receptor half-site"),
    ("TRTTTRY", 0.22, "FOX"),
    ("CWTTGTT", 0.22, "SOX"),
    ("ATGCAAAT", 0.25, "POU/OCT"),
    ("YTAWWWWTAR", 0.22, "MEF2"),
    ("GTCTAGAC", 0.20, "SMAD"),
    ("SCTTTGATS", 0.25, "TCF/LEF"),
    ("CGCCATNTT", 0.22, "YY1"),
    ("GCGKGGGCG", 0.20, "EGR"),
    ("CACCTG", 0.20, "additional bHLH E-box"),
)


def build(features, classes):
    if list(classes) != ["no_enhancer", "enhancer"]:
        raise ValueError("Expected no_enhancer, enhancer class order")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 401 - len(weight)
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def exact(word, coefficient):
        # ReLU is one for a complete match and zero otherwise, including Ns.
        weight = np.zeros((len(word), 4), dtype=np.float64)
        for j, base in enumerate(word):
            weight[j, _BASES.index(base)] = 1.0
        add(weight, 1.0 - len(word), coefficient)

    def motif(consensus, coefficient, tolerance=None, regulatory=False):
        # Mismatch costs reflect the information in each IUPAC position.
        # The positive-match representation also penalizes missing (N) input.
        specificity = np.asarray([
            np.log2(4.0 / len(_IUPAC[base])) for base in consensus
        ])
        information = float(specificity.sum())
        if tolerance is None:
            tolerance = max(1.5, 0.15 * information)
        weight = np.zeros((len(consensus), 4), dtype=np.float64)
        for j, base in enumerate(consensus):
            for letter in _IUPAC[base]:
                weight[j, _BASES.index(letter)] = specificity[j] / tolerance
        bias = 1.0 - information / tolerance
        pool = "mean" if regulatory and MODEL in _DENSITY_MODELS else "max"
        start, end = 0, 401 - len(consensus)
        if regulatory and MODEL == "focal_full":
            start, end = 80, 321 - len(consensus)
        if pool == "mean":
            # Convert the mean into a sum: each match contributes the original
            # hand-written coefficient, with no estimate from any examples.
            coefficient *= end - start
        add(weight, bias, coefficient, pool=pool, start=start, end=end)
        reverse = weight[::-1, ::-1].copy()
        if not np.array_equal(weight, reverse):
            add(reverse, bias, coefficient, pool=pool, start=start, end=end)

    gc = np.asarray([[0.0, 1.0, 1.0, 0.0]])
    if MODEL == "gc":
        add(gc, 0.0, 1.0)
        intercept = -0.45
    else:
        if MODEL in _GLOBAL_MODELS:
            # Preserve the original total linear GC coefficient, but distribute
            # it uniformly and omit the additional compositional hypotheses.
            add(gc, 0.0, 8.0 + 4.0)
            intercept = -0.45 * (8.0 + 4.0)
        else:
            # GC-rich accessible sequence, with a modest central prior.
            add(gc, 0.0, 8.0)
            add(gc, 0.0, 4.0, start=100, end=300)
            # Local GC enrichment remains visible in a mixed 400-base window.
            add(np.repeat(gc / 32.0, 32, axis=0), -0.50, 4.0)
            # CpG depletion is common in background human DNA. GpC partially
            # controls the contribution of GC to dinucleotide counts.
            exact("CG", 18.0)
            exact("GC", -4.0)
            intercept = -5.6

        if MODEL == "composition_repeats" or MODEL in _REGULATORY_MODELS:
            # Abundance, rather than mere presence, identifies simple repeats.
            for word in ("AAAAAA", "TTTTTT", "CCCCCC", "GGGGGG"):
                exact(word, -8.0)
            for word in ("CGCGCG", "GCGCGC"):
                exact(word, -12.0)
            for word in ("CACACACA", "ACACACAC", "GTGTGTGT", "TGTGTGTG"):
                exact(word, -6.0)
            # Two separated Alu consensus segments, on either strand. Their
            # long support makes these distinct from short GC-rich TF sites.
            motif("GGCCGGGCGCGGTGGC", -0.60, tolerance=6.0)
            motif("GTAATCCCAGCACTTTGGGAGGCC", -0.75, tolerance=8.0)

        if MODEL in _REGULATORY_MODELS:
            for consensus, coefficient, _family in _MOTIFS:
                if MODEL not in _CORE_MODELS or _family in _CORE_FAMILIES:
                    motif(consensus, coefficient, regulatory=True)
            # Fixed prior allowance for incidental motif matches in 400 bp.
            intercept -= 0.9

        if MODEL not in {"composition", "composition_repeats"} | _REGULATORY_MODELS:
            raise ValueError("Unknown hand-written model")

    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1, :] = coefficients
    return {"filters": filters, "V": v,
            "b": np.asarray([0.0, intercept], dtype=np.float64)}
