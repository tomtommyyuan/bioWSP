"""Hand-specified sequence evidence for a human TATA-less promoter.

All coefficients and motif choices are fixed biological heuristics.  There is
no training, data access, parameter search, or randomness in build().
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


def _reverse_complement(motif):
    return motif.translate(_COMPLEMENT)[::-1]


def build(features, classes):
    """Return the untrained, one-convolution-layer classifier."""
    if len(classes) != 2 or set(classes) != {"no_promoter", "promoter"}:
        raise ValueError("Expected the no_promoter and promoter classes")

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
        width = weight.shape[0]
        if end is None:
            end = 301 - width
        if not (1 <= width <= 32 and weight.shape == (width, 4)):
            raise ValueError("Invalid filter dimensions")
        if not (0 <= start < end <= 301 - width):
            raise ValueError("Invalid pooling interval")
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def composition(letters, width, threshold, coefficient,
                    pool="mean", start=0, end=None):
        # Averages matching bases within a window before applying the hinge.
        weight = np.zeros((width, 4), dtype=np.float64)
        for base in letters:
            weight[:, _BASES.index(base)] = 1.0 / width
        add(weight, -threshold, coefficient, pool, start, end)

    def motif(pattern, coefficient, left=0, right=300, pool="max",
              mismatches=0):
        # With zero allowed mismatches, activation is exactly 1 for a match
        # and 0 otherwise. N positions are wildcards, with zero weight.
        # For repeat recognition, allow a fixed number of mismatches and
        # decrease activation linearly as mismatches accumulate.
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        informative = 0
        scale = float(mismatches + 1)
        for position, code in enumerate(pattern):
            if code == "N":
                continue
            informative += 1
            for base in _IUPAC[code]:
                weight[position, _BASES.index(base)] = 1.0 / scale
        bias = -(informative - mismatches - 1) / scale
        add(weight, bias, coefficient, pool, left,
            right - len(pattern) + 1)

    def both_strands(pattern, coefficient, right=160, mismatches=0):
        motif(pattern, coefficient, right=right, mismatches=mismatches)
        reverse = _reverse_complement(pattern)
        if reverse != pattern:
            motif(reverse, coefficient, right=right, mismatches=mismatches)

    # CpG islands are the strongest sequence clue for TATA-less promoters.
    # The extra proximal terms emphasize the portion containing either TSS.
    composition("CG", 1, 0.0, 2.4)
    composition("CG", 1, 0.0, 0.8, end=80)
    motif("CG", 45.0, pool="mean")
    motif("CG", 20.0, right=80, pool="mean")

    # GpC is a composition-matched control: it has the same two bases but
    # does not suffer CpG-specific depletion. Subtracting a fraction of its
    # frequency distinguishes CpG preservation from GC content alone.
    motif("GC", -10.0, pool="mean")
    motif("GC", -4.0, right=80, pool="mean")

    # Broad GC enrichment, a proximal GC-rich patch, and attenuation of
    # the contribution from exceptionally GC-rich sequence.
    composition("CG", 32, 0.45, 2.0)
    composition("CG", 32, 0.45, 1.5, end=65)
    composition("CG", 32, 0.72, -3.0)
    composition("CG", 32, 0.50, 0.65, pool="max", end=65)

    # A small, bounded bonus for nearby CpGs at several separations.
    for gap in range(6):
        motif("CG" + "N" * gap + "CG", 0.12, right=128)

    # Proximal transcription-factor motifs. Each bonus is deliberately
    # small compared with the continuous CpG evidence. Search both strands
    # and count palindromic motifs only once.
    both_strands("GGGCGG", 0.22, right=140)        # SP1 / GC box
    both_strands("GGGGCGGG", 0.14, right=140)      # extended GC box
    both_strands("SCGGAARY", 0.36, right=180)      # ETS / GABP
    both_strands("GCGCNNGCGC", 0.50, right=180)    # NRF1
    both_strands("CACGTG", 0.20, right=160)       # USF / E-box
    both_strands("TGACGTCA", 0.35, right=180)     # CREB
    both_strands("GCCNNNGGC", 0.20, right=160)    # AP-2
    both_strands("CCAAT", 0.10, right=160)        # NF-Y
    both_strands("CGCCATNTT", 0.30, right=125)    # YY1
    both_strands("TTTSSCGC", 0.28, right=140)     # E2F
    both_strands("CACCC", 0.06, right=140)        # KLF / CACCC box

    # Inr YYANWYY has its initiating A at offset 2. On the forward strand
    # its expected start is 49 - 2 = 47. For a reverse-strand TSS at 10,
    # the reverse-complement motif starts at 10 - 4 = 6. Permit +/-2 bp.
    initiator = "YYANWYY"
    motif(initiator, 0.30, left=45, right=56)
    motif(_reverse_complement(initiator), 0.30, left=4, right=15)
    # The weaker pyrimidine/purine transition is common at initiation.
    motif("YR", 0.12, left=48, right=50)
    motif("YR", 0.12, left=10, right=12)

    # Alu copies are an important GC/CpG-rich genomic confounder. These
    # are conserved Alu fragments, with limited mismatch tolerance.
    both_strands("CCTGTAATCCCAGC", -1.10, right=300, mismatches=1)
    both_strands("GAGGCTGAGGCAGGAGAAT", -0.80, right=300, mismatches=3)

    # Do not let GC-only low-complexity tracts dominate the GC features.
    motif("C" * 12, -0.60)
    motif("G" * 12, -0.60)
    motif("CG" * 7, -1.00)
    motif("GC" * 7, -1.00)
    composition("C", 32, 0.65, -6.0)
    composition("G", 32, 0.65, -6.0)

    # The intercept only sets the operating threshold, not the AUROC.
    # It is a fixed heuristic, not a calibrated probability threshold.
    coefficients = np.asarray(coefficients, dtype=np.float64)
    V = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    V[classes.index("promoter")] = coefficients
    b[classes.index("promoter")] = -2.8
    return {"filters": filters, "V": V, "b": b}
