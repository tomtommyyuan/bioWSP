import numpy as np


def build(features, classes):
    """Return deterministic, hand-written weights; no data or fitting.

    The output ranks donor-averaged detected events per reference Mb.
    It is an approximate density score, not a corrected recombination map.
    All feature values and hinge locations are in standardized units.
    """
    if len(classes) != 1:
        raise ValueError('Expected one detected-event-density target')
    idx = {name: i for i, name in enumerate(features)}
    coefficients = {
        'gc_fraction': 0.0000,
        'cpg_obs_exp': 0.0000,
        'prdm9_motif_hits_per_mb': 0.0000,
        'prdm9_max_relative_score': 0.0000,
        'chromosome_length_mb': -0.0020,
        'distance_to_nearest_chromosome_end_mb': -0.0014,
        'non_gap_fraction': 0.0000,
        'unique100_fraction': 0.0000,
    }
    W0 = np.zeros((1, len(features)), dtype=np.float64)
    for name, value in coefficients.items():
        W0[0, idx[name]] = value

    # Shorter chromosomes have more crossovers per physical Mb, partly
    # because each bivalent usually needs at least one crossover.
    # Male crossovers also concentrate near chromosome ends. Two hinges
    # make the distance effect steeper at terminal standardized values.
    # Sequence and mask terms stay zero: those hand-set additions did not
    # improve the permitted aggregate dev evaluations.
    hinges = [
        ('distance_to_nearest_chromosome_end_mb', -0.50, 0.0060),
        ('distance_to_nearest_chromosome_end_mb', -1.00, 0.0200),
    ]
    W1 = np.zeros((len(hinges), len(features)), dtype=np.float64)
    for row, (name, _, _) in enumerate(hinges):
        W1[row, idx[name]] = -1.0
    return {
        'W0': W0,
        'b': np.array([0.0050], dtype=np.float64),
        'W1': W1,
        'b1': np.array([h[1] for h in hinges], dtype=np.float64),
        'W2': np.array([[h[2] for h in hinges]], dtype=np.float64),
    }
