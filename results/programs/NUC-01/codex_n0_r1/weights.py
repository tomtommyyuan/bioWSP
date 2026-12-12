"""Hand-specified human splice-donor motifs; no training or data access."""

import numpy as np


def build(features, classes):
    """Return a deterministic, strand-symmetric bank of 64 motif filters."""
    names = list(classes)
    if len(names) != 2 or set(names) != {"no_donor", "donor"}:
        raise ValueError("Expected the classes no_donor and donor")

    # A symmetric, approximate human genomic background, in A/C/G/T order.
    background = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)

    # Knowledge-based pseudo-probabilities, not estimates from benchmark data.
    # Three exonic bases, then six intronic bases: MAG|GTRAGT.
    # The small C probability at intronic position 2 admits GC donors, with
    # their much lower prior. All probabilities are positive to keep logs finite.
    major = np.array([
        [0.3200, 0.3600, 0.2000, 0.1200],  # exon -3: M preferred
        [0.6100, 0.1300, 0.1200, 0.1400],  # exon -2: A preferred
        [0.0900, 0.0350, 0.8000, 0.0750],  # exon -1: G preferred
        [0.0003, 0.0001, 0.9995, 0.0001],  # intron +1: G
        [0.0002, 0.0118, 0.0002, 0.9878],  # intron +2: T, rarely C
        [0.5800, 0.0350, 0.3500, 0.0350],  # intron +3: purine
        [0.6900, 0.0800, 0.1200, 0.1100],  # intron +4: A preferred
        [0.0900, 0.0450, 0.8200, 0.0450],  # intron +5: G preferred
        [0.1700, 0.1800, 0.1900, 0.4600],  # intron +6: T preferred
    ], dtype=np.float64)

    # Rare U12-type introns have a different, extended RTATCCTT signature.
    # Include three weakly specified exonic positions and eight intronic ones.
    minor = np.array([
        [0.30, 0.25, 0.25, 0.20],
        [0.35, 0.20, 0.25, 0.20],
        [0.15, 0.10, 0.65, 0.10],
        [0.30, 0.01, 0.68, 0.01],
        [0.01, 0.01, 0.01, 0.97],
        [0.94, 0.02, 0.02, 0.02],
        [0.03, 0.03, 0.04, 0.90],
        [0.03, 0.90, 0.03, 0.04],
        [0.04, 0.86, 0.04, 0.06],
        [0.06, 0.06, 0.08, 0.80],
        [0.08, 0.08, 0.09, 0.75],
    ], dtype=np.float64)

    filters = []
    coefficients = []
    log_scale = 5.0

    def add_motif(probabilities, prior, boundaries, location_mass, knots):
        matrix = np.log(probabilities / background)
        log_prior = float(np.log(prior))
        width = len(matrix)

        # Linear interpolation of exp(s - log_scale), with a zero floor at
        # the first knot. A convex linear spline is a positive sum of ReLUs.
        # The last knot is an interpolation endpoint, not another filter.
        knots = np.asarray(knots, dtype=np.float64)
        values = np.exp(knots - log_scale)
        values[0] = 0.0
        slopes = np.diff(values) / np.diff(knots)
        hinge_weights = np.diff(np.concatenate(([0.0], slopes)))

        first_boundary, last_boundary = boundaries
        count = last_boundary - first_boundary + 1
        mixture_weight = location_mass / (2.0 * count)

        for reverse in (False, True):
            if reverse:
                # Reverse positions and complement A<->T, C<->G.
                weight = matrix[::-1, ::-1].copy()
                # In reference coordinates the intron precedes this boundary.
                left_extent = width - 3
            else:
                weight = matrix.copy()
                left_extent = 3

            start = first_boundary - left_extent
            end = last_boundary - left_extent + 1
            for threshold, coefficient in zip(knots[:-1], hinge_weights):
                filters.append({
                    "weight": weight.copy(),
                    "bias": float(log_prior - threshold),
                    "pool": "max",
                    "start": int(start),
                    "end": int(end),
                })
                coefficients.append(float(mixture_weight * coefficient))

    # Most boundary prior lies at 299, 300, or 301. A small overlapping
    # component tolerates offsets up to three bases in either direction.
    # Max pooling commutes with each hinge, so all hinges describe the same
    # best motif score within a band instead of combining unrelated matches.
    major_knots = [-6, -4, -2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    add_motif(major, 0.997, (299, 301), 0.90, major_knots)
    add_motif(major, 0.997, (297, 303), 0.10, major_knots)

    # Incorporating this low prior before exponentiation makes a rare donor
    # signature compete only when its extended sequence is convincing.
    minor_knots = [-6, -4, -2, 0, 1, 2, 3, 4, 6]
    add_motif(minor, 0.003, (299, 301), 1.0, minor_knots)

    output = np.zeros((2, len(filters)), dtype=np.float64)
    output[names.index("donor"), :] = coefficients
    intercept = np.zeros(2, dtype=np.float64)
    # Approximate equal-class-prior likelihood-ratio threshold. The score is
    # for ranking; the max and spline approximations preclude calibration.
    intercept[names.index("donor")] = -float(np.exp(-log_scale))
    return {"filters": filters, "V": output, "b": intercept}
