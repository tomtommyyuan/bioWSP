"""Hand-specified, strand-symmetric human splice acceptor detector.

All probabilities, coefficients, and positions below are fixed biological
heuristics. No observations, fitting, or external resources are used.
"""

import numpy as np


def build(features, classes):
    """Return the prescribed one-convolution-layer model."""
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_acceptor", "acceptor"}:
        raise ValueError("Expected the no_acceptor and acceptor classes")

    # Approximate human genomic nucleotide frequencies, in A,C,G,T order.
    background = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)
    filters = []
    coefficients = []

    def add_pair(weight, bias, boundary, first, stop, coefficient):
        # 'boundary' is the first exonic base inside the forward filter.
        # Pool over proposed first-exonic-base coordinates [first, stop).
        start = first - boundary
        end = stop - boundary
        width = weight.shape[0]
        filters.append({
            "weight": weight.copy(), "bias": float(bias),
            "pool": "max", "start": start, "end": end,
        })
        coefficients.append(coefficient)
        # Reverse both the motif and its pooling interval. An input and its
        # reverse complement consequently have exactly the same score.
        filters.append({
            "weight": weight[::-1, ::-1].copy(), "bias": float(bias),
            "pool": "max", "start": 601 - width - end,
            "end": 601 - width - start,
        })
        coefficients.append(coefficient)

    def add_centered(weight, bias, boundary, core, shoulder):
        # AG at 298 or 299 is the primary forward-strand hypothesis.
        # The broader interval allows one additional base on either side.
        # Their reverse complements cover the corresponding minus sites.
        add_pair(weight, bias, boundary, 300, 302, core)
        add_pair(weight, bias, boundary, 299, 303, shoulder)

    def consensus(width, boundary, proximal=False):
        weight = np.zeros((width, 4), dtype=np.float64)
        for j in range(width):
            relative = j - boundary
            if relative in (-2, -1):
                continue
            if relative <= -23:
                probabilities = [0.24, 0.24, 0.18, 0.34]
            elif relative <= -17:
                probabilities = [0.17, 0.25, 0.13, 0.45]
            elif relative <= -6:
                probabilities = ([0.17, 0.31, 0.11, 0.41] if proximal
                                 else [0.13, 0.29, 0.09, 0.49])
            elif relative == -5:
                probabilities = [0.16, 0.32, 0.10, 0.42]
            elif relative == -4:
                probabilities = [0.20, 0.28, 0.18, 0.34]
            elif relative == -3:
                probabilities = [0.08, 0.65, 0.04, 0.23]
            elif relative == 0:
                probabilities = [0.25, 0.13, 0.47, 0.15]
            else:
                probabilities = [0.27, 0.23, 0.27, 0.23]
            weight[j] = np.log(np.array(probabilities) / background)

        # Exact AG gating, including rejection of an N at either position.
        # Losing a 64-point match cannot be offset by the flank scores.
        weight[boundary - 2, 0] = 64.0
        weight[boundary - 1, 2] = 64.0
        return weight

    # Thirty intronic bases and the first two exonic bases. Pyrimidine
    # enrichment is strongest nearer the junction; the distal region is
    # weakly weighted because the branch point can interrupt the tract.
    long_consensus = consensus(32, 30)
    add_centered(long_consensus, 4.5 - 128.0, 30, 0.35, 0.65)

    # A modest additional signal for sites with a shorter proximal tract.
    # Separate rectification lets proximal evidence survive a poor distal
    # tract. These coefficients sum to 0.35 at the primary coordinates.
    short_consensus = consensus(16, 14, proximal=True)
    add_centered(short_consensus, 2.0 - 128.0, 14, 0.12, 0.23)

    # Small canonical-site support even when both context scores clip to
    # zero. This avoids tying weak conventional sites with all motif-free
    # windows, while context remains the dominant signal.
    canonical = np.zeros((2, 4), dtype=np.float64)
    canonical[0, 0] = 1.0
    canonical[1, 2] = 1.0
    add_centered(canonical, -1.0, 2, 0.35, 0.65)

    output = np.zeros((2, len(filters)), dtype=np.float64)
    intercept = np.zeros(2, dtype=np.float64)
    output[labels.index("acceptor")] = np.array(coefficients)
    # A heuristic operating threshold only; this constant does not affect
    # AUROC. It has not been calibrated against any examples or labels.
    intercept[labels.index("acceptor")] = -5.5
    return {"filters": filters, "V": output, "b": intercept}
