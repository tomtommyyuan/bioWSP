import numpy as np


def build(features, classes):
    """Return deterministic, hand-set weights for ranking replication power.

    Approximate log target signal = log discovery signal + half the log
    genotype-variance ratio + half the log sample-size ratio. The feature
    scales and discovery shrinkage are assumptions, not fitted estimates.
    """
    idx = {name: i for i, name in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    replicated = classes.index('replicated')
    b[replicated] = -7.0  # Ranking offset only; not calibrated log odds.
    hidden, biases, output = [], [], []

    def piecewise(name, knots, values, scale):
        """Compile a linear spline into ReLU weights; hold ends constant."""
        knots = np.asarray(knots, dtype=float)
        values = np.asarray(values, dtype=float)
        slopes = np.diff(values) / np.diff(knots)
        b[replicated] += scale * values[0]
        slope_changes = np.diff(np.r_[0.0, slopes, 0.0])
        for knot, change in zip(knots, slope_changes):
            row = np.zeros(len(features), dtype=float)
            row[idx[name]] = 1.0
            hidden.append(row)
            biases.append(-knot)
            output.append(scale * change)

    # A GWAS lead is at least |Z| ~5.5. A typical lead has |Z| ~7.5;
    # the supplied standardized quantiles suggest Z/sd(Z) ~ x + 1.6.
    # Subtracting .5 from its square is a mild winner's-curse heuristic:
    # weaker selected discoveries receive proportionately more shrinkage.
    z_knots = [-0.75, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0,
               6.0, 9.0, 14.0, 22.0, 40.0, 80.0]
    piecewise('abs_z_discovery', z_knots,
              0.5 * np.log((np.asarray(z_knots) + 1.6) ** 2 - 0.5), 1.0)

    # MAF lies in [0, .5]. Approximate its standardization using the
    # supplied 1st/99th percentiles, then use genotype variance 2f(1-f).
    # Floor the reconstructed MAF at .01 because percentile anchors are
    # not true endpoints; extrapolation near zero would be unreliable.
    frequencies = np.array([0.01, 0.02, 0.04, 0.07,
                            0.10, 0.15, 0.22, 0.32, 0.42, 0.50])
    log_heterozygosity = np.log(2.0 * frequencies * (1.0 - frequencies))
    for name, low, high, scale in (
        ('maf_discovery', -1.18, 2.01, -0.5),
        ('maf_target_marginal', -1.13, 2.00, 0.5),
    ):
        knots = low + (high - low) * frequencies / 0.5
        piecewise(name, knots, log_heterozygosity, scale)

    # Half the log sample-size ratio enters log noncentrality. Allow an
    # SD of .5 for variation from trait-specific measurement subsets.
    W0[replicated, idx['log_effective_n_ratio']] = 0.25

    W1 = np.asarray(hidden)
    W2 = np.zeros((len(classes), len(hidden)), dtype=float)
    W2[replicated] = output
    return {'W0': W0, 'b': b, 'W1': W1,
            'b1': np.asarray(biases), 'W2': W2}
