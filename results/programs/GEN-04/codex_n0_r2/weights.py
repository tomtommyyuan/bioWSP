"""Hand-set approximation to transferable GWAS signal strength; no fitting."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"not_replicated", "replicated"}:
        raise ValueError("Expected the two replication classes")

    positive = classes.index("replicated")
    width = len(features)
    W0 = np.zeros((2, width), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    # This offset reflects the supplied rarity. It does not calibrate predictions.
    b[positive] = np.log(7.0 / 6847.0)
    hidden_rows, hidden_biases, output_weights = [], [], []
    margin_scale = 4.0  # A common positive scale has no effect on ranking.

    def piecewise(name, knots, values, weight, cap_upper=True):
        """Encode a continuous linear spline with a flat lower extension."""
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        weight = float(weight) * margin_scale
        b[positive] += weight * values[0]
        previous_slope = 0.0
        for knot, slope in zip(knots[:-1], slopes):
            row = np.zeros(width, dtype=np.float64)
            row[idx[name]] = 1.0
            hidden_rows.append(row)
            hidden_biases.append(-float(knot))
            output_weights.append(weight * (float(slope) - previous_slope))
            previous_slope = float(slope)
        if cap_upper:
            row = np.zeros(width, dtype=np.float64)
            row[idx[name]] = 1.0
            hidden_rows.append(row)
            hidden_biases.append(-float(knots[-1]))
            output_weights.append(-weight * previous_slope)

    # Expected target Z is approximately discovery |Z| times the square root
    # of the information ratio. Work on the log scale so power modifiers act
    # multiplicatively. The unknown raw normalization requires a hand-set
    # proxy: |Z| is proportional to 2.5 + standardized |Z|. Center at the
    # supplied median. Retain an increasing tail for the strongest signals.
    z_knots = np.array(
        [-0.75, -0.34, 0.25, 1.0, 2.0, 4.0, 7.0, 11.0, 17.0, 26.0, 40.0, 64.0]
    )
    piecewise(
        "abs_z_discovery",
        z_knots,
        np.log((z_knots + 2.5) / (2.5 - 0.34)),
        1.0,
        cap_upper=False,
    )

    # Approximate MAF scales, chosen by hand from the supplied ranges and
    # the physical bounds 0 <= MAF <= 0.5. A 1% floor limits sensitivity to
    # uncertain normalization of rare alleles. Frequency effects are shrunk
    # below the ideal 0.5 coefficient because these are only proxies and the
    # effective-N feature may already account for some information changes.
    maf_knots = np.array([0.01, 0.02, 0.04, 0.07, 0.12, 0.20, 0.30, 0.40, 0.50])
    log_heterozygosity = np.log(maf_knots * (1.0 - maf_knots))
    piecewise(
        "maf_target_marginal",
        (maf_knots - 0.185) / 0.160,
        log_heterozygosity,
        0.35,
    )
    piecewise(
        "maf_discovery",
        (maf_knots - 0.185) / 0.155,
        log_heterozygosity,
        -0.35,
    )

    # This input is standardized, not a raw log ratio. Use a modest positive
    # coefficient and cap at the supplied central range. Absolute target N
    # adds no separate term, to avoid counting sample-size information twice.
    piecewise("log_effective_n_ratio", [-0.55, 3.66], [0.0, 4.21], 0.07)

    # Weak, bounded transferability adjustments. European LD is indirect
    # evidence about target tagging, so it must not dominate discovery power.
    piecewise("abs_af_difference", [-1.0, 3.5], [0.0, 4.5], -0.020)
    piecewise("ld_tag_count_r2_80", [-0.30, 4.0], [0.0, 4.30], -0.010)
    piecewise("ld_score_sum_r2", [-0.32, 4.0], [0.0, 4.32], -0.015)
    piecewise("n_significant_within_1mb", [-0.29, 3.0], [0.0, 3.29], 0.020)

    # Signed effects, trait-scale effect sizes/SEs, redundant P values,
    # allele coding, lead spacing, and transition status have no terms.
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[positive] = np.asarray(output_weights, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
