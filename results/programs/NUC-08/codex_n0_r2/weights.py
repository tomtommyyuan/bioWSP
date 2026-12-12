"""Hand-specified, strand-symmetric sequence priors for H3K36me3.

No parameters are estimated from data.  All coefficients below are deliberately
small biological heuristics except for the dominant GC-composition signal.
"""

import numpy as np


def build(features, classes):
    """Return the prescribed one-layer CNN without accessing external state."""
    del features
    class_names = list(classes)
    if len(class_names) != 2 or set(class_names) != {
        "no_H3K36me3", "H3K36me3"
    }:
        raise ValueError("Expected the two H3K36me3 benchmark classes")

    filters = []
    coefficients = []
    alphabet = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "M": "AC", "N": "ACGT",
    }

    def add(weight, bias, coefficient, pool="mean", region=(0, 1000),
            count=False):
        weight = np.array(weight, dtype=np.float64, copy=True)
        start = region[0]
        end = region[1] - weight.shape[0] + 1
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": start,
            "end": end,
        })
        # Mean pooling times the number of starts equals a sum of activations.
        coefficients.append(float(coefficient) * (end - start if count else 1))

    def add_both(weight, bias, coefficient, **kwargs):
        weight = np.asarray(weight, dtype=np.float64)
        add(weight, bias, coefficient, **kwargs)
        # Complement columns A,C,G,T -> T,G,C,A and reverse the positions.
        add(weight[::-1, ::-1], bias, coefficient, **kwargs)

    def exact(pattern):
        """Activation is one for a complete IUPAC match, otherwise zero.

        N in a pattern is an unconstrained position, including an unknown input
        base.  Other positions require an observed allowed nucleotide.
        """
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        constrained = 0
        for j, symbol in enumerate(pattern):
            if symbol == "N":
                continue
            constrained += 1
            for base in iupac[symbol]:
                weight[j, alphabet.index(base)] = 1.0
        return weight, 1.0 - constrained

    # GC-rich sequence is a broad prior for gene density and expressed exons.
    # The central half receives a modest extra contribution because the input
    # windows contain peaks. Both pooling intervals are symmetric under RC.
    gc = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc, 0.0, 5.5)
    add(gc, 0.0, 1.5, region=(250, 750))

    # Gene-body H3K36me3 and CpG-island promoters have different distributions.
    # Penalize isolated CpGs mildly; clustered CpGs get an additional penalty.
    weight, bias = exact("CG")
    add(weight, bias, -6.0)
    add(weight, bias, -2.0, region=(250, 750))

    local_gc = np.repeat(gc / 32.0, 32, axis=0)
    add(local_gc, -0.45, 2.0)
    add(local_gc, -0.45, 1.0, region=(250, 750))
    add(local_gc, -0.70, -3.0)
    local_at = np.repeat(np.array([[1.0, 0.0, 0.0, 1.0]]) / 32.0,
                         32, axis=0)
    add(local_at, -0.80, -2.0)

    # Each pattern is its own reverse complement. These six exact-match
    # filters measure short-range CpG clustering without fitting a GC model.
    for gap in range(6):
        weight, bias = exact("CG" + "N" * gap + "CG")
        add(weight, bias, -12.0)

    # Qualitative donor consensus MAG|GTRAGT. The invariant intronic GT has
    # much larger mismatch costs than the variable surrounding positions.
    # These are hand-chosen match scores, not an empirically estimated PWM.
    donor = np.array([
        [0.50, 0.50, 0.00, 0.00],
        [1.00, 0.00, 0.00, 0.00],
        [-0.50, -0.50, 1.00, -0.50],
        [-4.00, -4.00, 2.00, -4.00],
        [-4.00, -4.00, -4.00, 2.00],
        [0.75, -0.25, 0.75, -0.25],
        [0.75, 0.00, 0.00, 0.00],
        [-0.50, -0.50, 1.00, -0.50],
        [0.00, 0.00, 0.00, 0.50],
    ]) / 2.0
    add_both(donor, -7.5 / 2.0, 0.28, pool="max")
    add_both(donor, -7.5 / 2.0, 0.08, count=True)

    # Polypyrimidine tract followed by NCAG|G. The terminal AG is essential;
    # the upstream tract and the first exonic G are softer preferences.
    acceptor = np.array(
        [[-0.25, 0.25, -0.25, 0.25]] * 12
        + [[0.00, 0.00, 0.00, 0.00],
           [-0.50, 0.75, -0.50, -0.50],
           [1.50, -2.50, -2.50, -2.50],
           [-2.50, -2.50, 1.50, -2.50],
           [0.00, 0.00, 0.25, 0.00]]
    ) / 2.0
    add_both(acceptor, -5.0 / 2.0, 0.18, pool="max")
    add_both(acceptor, -5.0 / 2.0, 0.04, count=True)

    # Weak purine-rich exon/splicing-enhancer-like signals. Max pooling caps
    # each motif's contribution, so tandem copies cannot dominate the score.
    for pattern in ("GAAGAA", "GAAGAG", "GAGGAA", "GAGGAG"):
        weight, bias = exact(pattern)
        add_both(weight, bias, 0.045, pool="max")

    # Coding sequence can have a three-base compositional periodicity. Use
    # all phases and signs for both GC and purine content; this makes the
    # combined feature independent of coding frame and strand. The threshold
    # suppresses small fluctuations; this remains a deliberately weak cue.
    for channel_mask in (
        np.array([0.0, 1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 1.0, 0.0]),
    ):
        # Centering gives an unknown base zero contrast on either strand.
        centered_mask = channel_mask - 0.5
        for phase in range(3):
            contrast = np.array([
                1.0 if j % 3 == phase else -0.5 for j in range(30)
            ]) / 10.0
            for sign in (-1.0, 1.0):
                weight = sign * contrast[:, None] * centered_mask[None, :]
                add(weight, -0.18, 0.25)

    # Small penalties for long simple tracts, whose composition alone is
    # misleading. Homopolymer reverse complements occur as explicit pairs;
    # each alternating AT pattern is itself reverse-complement symmetric.
    for base in alphabet:
        weight, bias = exact(base * 10)
        add(weight, bias, -5.0)
    for pattern in ("AT" * 6, "TA" * 6):
        weight, bias = exact(pattern)
        add(weight, bias, -6.0)

    positive = class_names.index("H3K36me3")
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[positive] = coefficients
    b = np.zeros(2, dtype=np.float64)
    # A rough, unfitted operating threshold. This does not affect AUROC.
    b[positive] = -3.2
    return {"filters": filters, "V": V, "b": b}
