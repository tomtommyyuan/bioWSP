import numpy as np


def build(features, classes):
    """Hand-specified priors for detected male crossover-event density.

    No observations, estimated scaling statistics, or fitted parameters are used.
    The two components are a background and a stronger distal contribution.
    Their scores are in units of log2 density, on the supplied standardized inputs.
    """
    names = (
        'gc_fraction',
        'cpg_obs_exp',
        'prdm9_motif_hits_per_mb',
        'prdm9_max_relative_score',
        'chromosome_length_mb',
        'distance_to_nearest_chromosome_end_mb',
        'non_gap_fraction',
        'unique100_fraction',
    )
    if len(features) != len(names) or set(features) != set(names):
        raise ValueError('Expected the eight reference-genome features.')
    if len(classes) != 1:
        raise ValueError('Expected one detected-event-density target.')
    idx = {name: i for i, name in enumerate(features)}

    # These are biological priors, chosen by hand, not regression coefficients.
    # A one-SD increase in GC modestly increases both components; a one-SD
    # increase in distance strongly reduces the terminal contribution.
    # Length receives only a weak effect because distance already accounts for
    # much of the elevated average density on short chromosomes.
    background = (0.45, 0.06, 0.02, 0.0, -0.14, -0.18, 0.015, 0.06)
    distal = (0.32, 0.04, 0.015, 0.0, -0.04, -2.60, 0.015, 0.06)
    amplitudes = (0.0042, 0.0018)

    # Fixed analytic ReLU representation of a piecewise-linear approximation
    # to 2**score. The knots and the power-of-two function are specified a
    # priori; this is basis construction, with no data, loss, or optimization.
    # Half-unit spacing limits interpolation error to about 1.51% inside the
    # knot range. Constant lower and linear upper tails keep outputs finite
    # and positive for arbitrary finite, reasonably sized synthetic inputs.
    knots = np.array([
        -6.0, -5.5, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0,
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5,
        3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
    ], dtype=np.float64)
    levels = np.exp2(knots)
    slopes = np.diff(levels) / np.diff(knots)
    slope_changes = np.concatenate((slopes[:1], np.diff(slopes)))

    rows, offsets, output_weights = [], [], []
    for coefficients, amplitude in zip((background, distal), amplitudes):
        direction = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in zip(names, coefficients):
            direction[idx[name]] = coefficient
        for knot, change in zip(knots[:-1], slope_changes):
            rows.append(direction.copy())
            offsets.append(-knot)
            output_weights.append(amplitude * change)

    return {
        'W0': np.zeros((1, len(features)), dtype=np.float64),
        'b': np.array([sum(amplitudes) * levels[0]], dtype=np.float64),
        'W1': np.asarray(rows, dtype=np.float64),
        'b1': np.asarray(offsets, dtype=np.float64),
        'W2': np.asarray([output_weights], dtype=np.float64),
    }
