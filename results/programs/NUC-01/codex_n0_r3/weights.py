"""Hand-specified donor likelihoods; no data, training, or external state."""

import numpy as np


# Approximate human genomic composition, in A, C, G, T order.
BACKGROUND = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)

# U2 donor positions -3, -2, -1, +1, +2, +3, +4, +5, +6.
# The two core rows are replaced by exact dinucleotide gates below.
U2_GT = np.array([
    [0.33, 0.36, 0.19, 0.12],
    [0.62, 0.12, 0.13, 0.13],
    [0.09, 0.04, 0.79, 0.08],
    [0.00, 0.00, 1.00, 0.00],
    [0.00, 0.00, 0.00, 1.00],
    [0.58, 0.04, 0.35, 0.03],
    [0.69, 0.08, 0.12, 0.11],
    [0.10, 0.06, 0.78, 0.06],
    [0.17, 0.16, 0.19, 0.48],
], dtype=np.float64)

# GC donors generally require a stronger surrounding U2 consensus.
U2_GC = np.array([
    [0.35, 0.40, 0.15, 0.10],
    [0.76, 0.08, 0.08, 0.08],
    [0.04, 0.02, 0.91, 0.03],
    [0.00, 0.00, 1.00, 0.00],
    [0.00, 1.00, 0.00, 0.00],
    [0.76, 0.03, 0.18, 0.03],
    [0.78, 0.06, 0.09, 0.07],
    [0.06, 0.03, 0.87, 0.04],
    [0.12, 0.12, 0.14, 0.62],
], dtype=np.float64)

# Minor-spliceosome donors: [G/A]TATCCTT.  Exonic positions -3 and
# -2 are deliberately uninformative; the intronic consensus is longer.
U12 = np.array([
    [0.29, 0.21, 0.21, 0.29],
    [0.29, 0.21, 0.21, 0.29],
    [0.30, 0.15, 0.40, 0.15],
    [0.00, 0.00, 1.00, 0.00],
    [0.00, 0.00, 0.00, 1.00],
    [0.90, 0.03, 0.04, 0.03],
    [0.03, 0.03, 0.04, 0.90],
    [0.03, 0.90, 0.04, 0.03],
    [0.04, 0.86, 0.05, 0.05],
    [0.05, 0.06, 0.05, 0.84],
    [0.08, 0.08, 0.08, 0.76],
], dtype=np.float64)


def _spline(knots):
    """Positive ReLU coefficients for an exponential linear interpolant.

    Sum_i coefficient_i * relu(z - knot_i) approximates exp(z), with
    exp(knots[0]) removed and the lower tail clipped.  The final knot
    defines the last segment's slope, rather than another filter.
    """
    knots = np.asarray(knots, dtype=np.float64)
    slopes = np.diff(np.exp(knots)) / np.diff(knots)
    coefficients = np.diff(np.concatenate(([0.0], slopes)))
    return zip(knots[:-1], coefficients)


def build(features, classes):
    """Return 64 fixed filters and a two-class linear likelihood readout."""
    del features
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_donor", "donor"}:
        raise ValueError("Expected the classes no_donor and donor")

    filters = []
    readout = []

    def add_family(probabilities, core, prior, bands, knots):
        # All non-core positions contribute a log likelihood ratio.
        weight = np.zeros_like(probabilities, dtype=np.float64)
        for j in range(len(probabilities)):
            if j not in (3, 4):
                weight[j] = np.log(probabilities[j] / BACKGROUND)

        # An incorrect or unknown core base must turn every hinge off.
        # Non-core scores plus the lowest hinge offset are below 32.
        gate = 32.0
        for j, base in zip((3, 4), core):
            weight[j, :] = -gate
            weight[j, base] = gate

        # Conditional on a donor subtype its dinucleotide is fixed.
        core_ratio = 1.0 / (BACKGROUND[core[0]] * BACKGROUND[core[1]])
        width = len(weight)
        for radius, per_position_mass in bands:
            # b is the boundary between bases b-1 and b; forward motifs
            # start at b-3. Bands are inclusive in boundary coordinates.
            lo = 300 - radius - 3
            hi = 300 + radius - 3 + 1
            count = hi - lo
            for reverse in (False, True):
                if reverse:
                    oriented = weight[::-1, ::-1].copy()
                    start = 600 - width - hi + 1
                    end = 600 - width - lo + 1
                else:
                    oriented = weight.copy()
                    start, end = lo, hi
                for threshold, coefficient in _spline(knots):
                    filters.append({
                        "weight": oriented.copy(),
                        "bias": float(-2.0 * gate - threshold),
                        "pool": "mean",
                        "start": int(start),
                        "end": int(end),
                    })
                    # Mean pooling times count is a sum over candidate
                    # boundaries. Both gene orientations have prior 1/2.
                    readout.append(float(
                        coefficient * count * per_position_mass
                        * 0.5 * prior * core_ratio
                    ))

    # Nested bands give boundary probabilities:
    # b=300: .46; b=299/301: .22 each; b=298/302: .05 each.
    # Six hinges x three bands x two orientations = 36 filters.
    add_family(
        U2_GT, (2, 3), 0.9900,
        ((0, 0.24), (1, 0.17), (2, 0.05)),
        (-8.0, -4.0, -1.0, 1.0, 3.0, 5.0, 7.0),
    )

    # Three hinges x two bands x two orientations = 12 filters.
    # The broader rare-site prior gives .30/.30/.30 in the middle and
    # .05 at each outer boundary, summing to one.
    add_family(
        U2_GC, (2, 1), 0.0080,
        ((1, 0.25), (2, 0.05)),
        (-6.0, 0.0, 3.5, 7.5),
    )

    # Four hinges x two orientations for each U12 dinucleotide = 16.
    for core, prior in (((2, 3), 0.0015), ((0, 3), 0.0005)):
        add_family(
            U12, core, prior, ((1, 1.0 / 3.0),),
            (-4.0, 0.0, 3.0, 5.5, 8.0),
        )

    # With balanced classes, a likelihood ratio above one favors donor.
    # The reported score is the approximate likelihood ratio minus one;
    # no logarithm is needed for AUROC because it is monotone.
    v = np.zeros((2, len(filters)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    donor = labels.index("donor")
    v[donor] = np.asarray(readout)
    b[donor] = -1.0
    return {"filters": filters, "V": v, "b": b}
