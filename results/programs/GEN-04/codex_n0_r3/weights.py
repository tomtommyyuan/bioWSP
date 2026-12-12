"""Hand-specified, deterministic ranking by approximate target signal strength.

No data are used to choose these constants. The raw-scale reconstructions below
are deliberately approximate biological priors, not recovered preprocessing
parameters. The returned logits are ranking scores, not calibrated probabilities.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("replicated")
    n_features = len(features)
    W0 = np.zeros((len(classes), n_features), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    output_weights = []

    def hinge(feature, knot, coefficient):
        row = np.zeros(n_features, dtype=np.float64)
        row[idx[feature]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-float(knot))
        output_weights.append(float(coefficient))

    def spline(feature, knots, values, sign=1.0, cap=True):
        """Constant left tail; linear interpolation; optionally constant right tail."""
        knots = np.asarray(knots, dtype=np.float64)
        values = sign * np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        b[positive] += values[0]
        hinge(feature, knots[0], slopes[0])
        for j in range(1, len(knots) - 1):
            hinge(feature, knots[j], slopes[j] - slopes[j - 1])
        if cap:
            hinge(feature, knots[-1], -slopes[-1])

    # Expected target Z is approximately |Z_EUR| * sqrt(N_SAS / N_EUR)
    # * sqrt(heterozygosity_SAS / heterozygosity_EUR), times portability.
    # Taking logs makes these factors additive and preserves their ranking.
    # This illustrative discovery scale places the 1st percentile near the
    # genome-wide threshold, the median near 7.2, and the 99th near 28.
    z_knots = np.array(
        [-0.70, -0.25, 0.25, 1.0, 2.0, 3.5, 5.5, 8.5,
         13.0, 20.0, 32.0, 50.0, 80.0], dtype=np.float64
    )
    z_values = np.log((8.8 + 4.75 * z_knots) / 8.8)
    spline("abs_z_discovery", z_knots, z_values, cap=False)

    # Effective sample size already includes the target sample count. Its
    # original log-scale SD is unknown. A small 0.025 coefficient expresses
    # modest variation in the ancestry sample-size ratio within one biobank.
    W0[positive, idx["log_effective_n_ratio"]] = 0.025

    # Approximate MAF scales put the supplied 1st percentiles near 0.007 and
    # the 99th percentiles near 0.49. A 0.01 offset in each allele frequency
    # softens corrections near zero, where reconstructing MAF is least reliable.
    # Both tails are capped at biologically meaningful frequencies.
    maf_knots = np.array(
        [0.005, 0.01, 0.02, 0.04, 0.075, 0.125, 0.20, 0.30, 0.40, 0.50],
        dtype=np.float64,
    )
    log_information = 0.5 * np.log(
        (maf_knots + 0.01) * (1.0 - maf_knots + 0.01)
    )
    spline(
        "maf_discovery", (maf_knots - 0.185) / 0.150,
        log_information, sign=-1.0,
    )
    spline(
        "maf_target_marginal", (maf_knots - 0.181) / 0.154,
        log_information,
    )

    # Small, bounded portability penalties. Frequency divergence and broad
    # European tagging can indicate changes in lead-to-causal LD, but neither
    # is direct evidence about the South Asian association.
    spline(
        "abs_af_difference", [-0.34, 1.0, 3.42, 8.0],
        [0.0, -0.025, -0.080, -0.140],
    )
    spline(
        "ld_tag_count_r2_80", [-0.30, 1.0, 3.90, 8.0],
        [0.0, -0.008, -0.022, -0.035],
    )
    spline(
        "ld_score_sum_r2", [-0.32, 1.0, 3.85, 8.0],
        [0.0, -0.008, -0.022, -0.035],
    )

    # Signed effects, raw effect units, duplicate significance measures,
    # sample count already represented by the ratio, local lead density,
    # distance, and substitution type intentionally have zero weight.
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    W2[positive] = np.asarray(output_weights, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
