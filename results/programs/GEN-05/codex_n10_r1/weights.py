"""Hand-specified LD-transfer score. No parameters are learned."""
import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    retained = classes.index("ld_retained")
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, effects = [], [], []

    def linear(name, value):
        W0[retained, idx[name]] += value

    def hinge(coefficients, offset, effect):
        row = np.zeros(n, dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(offset)
        effects.append(effect)

    # Source LD and physical separation supply the haplotype prior.
    linear("source_r2", 0.80)
    linear("log1p_distance_bp", -0.50)
    linear("abs_af_shift_index", -0.10)
    linear("abs_af_shift_tag", -0.10)

    # Similar target minor-allele frequencies are necessary in either LD phase.
    # Small affine corrections reflect the nearly identical supplied ranges.
    delta = {"maf_target_index": 1.0, "maf_target_tag": -0.985}
    hinge(delta, 0.015, -8.0)
    hinge({name: -value for name, value in delta.items()}, -0.015, -8.0)

    # Exact near-equality of alternate frequencies is additional evidence
    # for coupling. A bounded bonus avoids penalizing repulsion-phase pairs.
    hinge({"abs_af_difference_target": -1.0}, -0.65, 3.0)

    # At r^2 = 0.8, an allowable MAF gap is approximately
    # (2/9) * m * (1-m), where m is the pair's mean target MAF.
    # The supplied standardized ranges put this near 0.30 at the
    # central frequency, with a slope near 0.11 in standardized units.
    # A slightly stricter rare-allele envelope accounts for curvature.
    for sign in (-1.0, 1.0):
        hinge({"maf_target_index": sign - 0.085,
               "maf_target_tag": -0.985 * sign - 0.085},
              sign * 0.015 - 0.30, -8.0)

    # Additional shoulders approximate increasing loss of the maximum
    # feasible r^2 at 0.95 and 0.90, before reaching the label boundary.
    for gap, slope in ((0.07, 0.035), (0.14, 0.07)):
        for sign in (-1.0, 1.0):
            hinge({"maf_target_index": sign - slope / 2,
                   "maf_target_tag": -0.985 * sign - slope / 2},
                  sign * 0.015 - gap, -4.0)

    # Nearly complete source LD gives extra evidence of a shared branch.
    hinge({"source_r2": 1.0}, -0.95, 2.0)

    W1 = np.asarray(hidden, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[retained] = effects
    return {"W0": W0, "b": b, "W1": W1,
            "b1": np.asarray(offsets, dtype=np.float64), "W2": W2}

