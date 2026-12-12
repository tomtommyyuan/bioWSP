import numpy as np


def build(features, classes):
    """Hand-specified sequence proxies for transcription-associated H3K36me3.

    No observations, fitted parameters, external resources, or randomness are
    used. All pooling covers the full window, and directional motifs occur in
    reverse-complement pairs. The resulting score is strand invariant.
    """
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_H3K36me3", "H3K36me3"}:
        raise ValueError("Expected no_H3K36me3 and H3K36me3 classes")

    filters = []
    coefficients = []
    alphabet = "ACGT"

    def add(weight, bias, coefficient, pool="mean"):
        matrix = np.asarray(weight, dtype=np.float64)
        filters.append({
            "weight": matrix.copy(),
            "bias": float(bias),
            "pool": pool,
            "start": 0,
            "end": 1001 - len(matrix),
        })
        coefficients.append(float(coefficient))

    def consensus(allowed, importance=None, budget=1.0):
        """Perfect match scores 1; mismatches consume a fixed score budget.

        An empty allowed-base string is a wildcard with zero weight. A missing
        (N) input cannot supply evidence for a required base. Positive matching
        weights and a negative bias avoid spurious matches in all-N windows.
        """
        if importance is None:
            importance = [1.0] * len(allowed)
        matrix = np.zeros((len(allowed), 4), dtype=np.float64)
        total = 0.0
        for position, (bases, strength) in enumerate(zip(allowed, importance)):
            if bases:
                value = float(strength) / budget
                total += value
                for base in bases:
                    matrix[position, alphabet.index(base)] = value
        return matrix, 1.0 - total

    def add_both_strands(matrix, bias, coefficient, pool="max"):
        add(matrix, bias, coefficient, pool)
        add(matrix[::-1, ::-1], bias, coefficient, pool)

    # Broad composition: active gene bodies tend to occupy GC-richer sequence.
    # The score changes by 0.8 for a ten-percentage-point change in GC content.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 8.0)

    # A small allowance for a short GC-rich exon inside a lower-GC intron.
    # This contributes at most 0.375, so one local patch cannot dominate.
    local_gc = np.tile([0.0, 1.0 / 32.0, 1.0 / 32.0, 0.0], (32, 1))
    add(local_gc, -20.0 / 32.0, 1.0, "max")

    # CpG-rich promoters are a different chromatin context from elongating
    # gene bodies. A modest CpG penalty is supplemented by a nonlinear proxy
    # for local CpG density. These palindromic features need no strand copies.
    matrix, bias = consensus(["C", "G"])
    add(matrix, bias, -8.0)
    for gap in range(9):
        matrix, bias = consensus(["C", "G"] + [""] * gap + ["C", "G"])
        add(matrix, bias, -16.0)

    # Low-complexity DNA is weak evidence against a uniquely mappable active
    # gene body. Mean pooling measures the extent of a repeat, so a single
    # short tract incurs only a small penalty. Include every phase and strand
    # of all mono- and dinucleotide repeats, without duplicating homopolymers.
    patterns = [base * 12 for base in alphabet]
    patterns += [
        (left + right) * 6
        for left in alphabet
        for right in alphabet
        if left != right
    ]
    for pattern in patterns:
        matrix, bias = consensus(list(pattern))
        add(matrix, bias, -6.0)

    # Splice donor MAG|GTRAGT. Either invariant intronic GT mismatch eliminates
    # the activation; one mismatch elsewhere retains half the perfect score.
    matrix, bias = consensus(
        ["AC", "A", "G", "G", "T", "AG", "A", "G", "T"],
        [1.0, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0],
        budget=2.0,
    )
    add_both_strands(matrix, bias, 0.35)

    # A pyrimidine tract followed by NCAG|R approximates a splice acceptor.
    # The invariant AG is required; tract imperfections are tolerated.
    matrix, bias = consensus(
        ["CT"] * 10 + ["", "C", "A", "G", "AG"],
        [0.25] * 10 + [0.0, 0.5, 2.0, 2.0, 0.5],
    )
    add_both_strands(matrix, bias, 0.20)

    # A fixed, uncalibrated decision offset. It has no effect on AUROC.
    # Symmetric logits make their difference exactly the hand-written score.
    coefficients = np.asarray(coefficients, dtype=np.float64)
    positive = labels.index("H3K36me3")
    negative = labels.index("no_H3K36me3")
    output = np.empty((2, len(filters)), dtype=np.float64)
    output[positive] = coefficients / 2.0
    output[negative] = -coefficients / 2.0
    intercept = np.empty(2, dtype=np.float64)
    intercept[positive] = -3.75 / 2.0
    intercept[negative] = 3.75 / 2.0
    return {"filters": filters, "V": output, "b": intercept}
