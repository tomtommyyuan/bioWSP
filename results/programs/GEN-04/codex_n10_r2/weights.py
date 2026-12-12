"""Hand-written power-based ranking of cross-ancestry GWAS replication.

All constants are manual scientific approximations. This module neither fits
parameters nor accesses files, processes, random generators, or the network.
The score is a ranking statistic, not a calibrated replication probability.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("replicated")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden_rows, hidden_biases, output_weights = [], [], []

    def curve(name, knots, values, scale=1.0, upper_slope=None):
        """Represent a hand-specified piecewise linear curve using ReLUs."""
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        last_slope = slopes[-1] if upper_slope is None else upper_slope
        changes = np.diff(np.r_[0.0, slopes, last_slope])
        b[positive] += scale * values[0]
        for knot, change in zip(knots, changes):
            if change == 0:
                continue
            row = np.zeros(len(features), dtype=np.float64)
            row[idx[name]] = 1.0
            hidden_rows.append(row)
            hidden_biases.append(-knot)
            output_weights.append(scale * change)

    # At the discovery threshold, |Z| is about 5.5. The published standardized
    # quantiles suggest |Z| is proportional to x + 2.45. Only ranking matters.
    z_knots = np.array([-0.72, -0.34, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    z_proxy = z_knots + 2.45
    # A modest inverse-Z shrinkage reflects selection inflation near the
    # European significance threshold while barely changing very strong hits.
    curve("abs_z_discovery", z_knots, np.log(z_proxy - 1.0 / z_proxy))

    # Expected target Z is discovery Z times sqrt(N ratio) and the square root
    # of the target/discovery genotype-variance ratio. Approximate the MAF scale
    # using the supplied quantiles and its biological range [0, 0.5]. The true
    # standardization constants are unknown: retain only a quarter of this
    # correction and flatten it below MAF 0.01 to limit rare-allele sensitivity.
    maf_knots = np.array([0.01, 0.02, 0.04, 0.08, 0.15,
                          0.25, 0.35, 0.45, 0.5])
    log_sd = 0.5 * np.log(maf_knots * (1.0 - maf_knots))
    for name, lower, upper, sign in (
        ("maf_discovery", -1.20, 2.04, -1.0),
        ("maf_target_marginal", -1.16, 2.03, 1.0),
    ):
        standardized = lower + 2.0 * maf_knots * (upper - lower)
        curve(name, standardized, log_sd, scale=0.25 * sign, upper_slope=0.0)

    # A conservative log-power increment; the raw log-ratio SD is unavailable.
    W0[positive, idx["log_effective_n_ratio"]] = 0.10
    # A ranking-only offset. It does not calibrate probabilities or affect AP.
    b[positive] -= 2.5
    W1 = np.asarray(hidden_rows, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    W2[positive] = output_weights
    return {"W0": W0, "b": b, "W1": W1,
            "b1": np.asarray(hidden_biases, dtype=np.float64), "W2": W2}
