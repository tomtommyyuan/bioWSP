import numpy as np


def build(features, classes):
    """Hand-specified priors for detected male crossover density; no fitting."""
    names = (
        "gc_fraction",
        "cpg_obs_exp",
        "prdm9_motif_hits_per_mb",
        "prdm9_max_relative_score",
        "chromosome_length_mb",
        "distance_to_nearest_chromosome_end_mb",
        "non_gap_fraction",
        "unique100_fraction",
    )
    if len(classes) != 1:
        raise ValueError("Expected one detected-event-density target")
    if len(features) != len(names) or set(features) != set(names):
        raise ValueError("Expected the eight reference-genome features")
    idx = {name: i for i, name in enumerate(features)}

    def axis(coefficients):
        result = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in zip(names, coefficients):
            result[idx[name]] = coefficient
        return result

    # A broad background propensity. All coefficients act on standardized
    # features, not physical units. Modest length dependence avoids counting
    # the higher proportion of terminal windows on short chromosomes twice.
    background = axis((0.28, 0.02, 0.04, 0.0, -0.08, -0.15, 0.012, 0.045))

    # A piecewise-linear approximation to 0.0045 * exp(background @ x).
    # These fixed knots and analytical slopes approximate a chosen function;
    # they are not estimates from real or synthetic observations. A constant
    # lower tail and a linear upper tail keep every prediction positive and
    # avoid exponential growth outside the expected feature range.
    knots = np.array((-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0))
    values = 0.0045 * np.exp(knots)
    slopes = np.diff(values) / np.diff(knots)
    increments = np.diff(np.concatenate(([0.0], slopes)))
    rows = [background.copy() for _ in increments]
    biases = list(-knots[:-1])
    outputs = list(increments)

    # Male meiosis has strong distal enrichment, with much less change deep
    # inside chromosome arms. Sequence context and reference callability
    # gently modulate this component as well as the broad background.
    distal = axis((0.10, 0.01, 0.015, 0.0, -0.02, -1.0, 0.01, 0.035))
    for threshold, increment in (
        (-0.40, 0.002),
        (0.30, 0.004),
        (0.75, 0.008),
        (1.05, 0.012),
    ):
        rows.append(distal.copy())
        biases.append(-threshold)
        outputs.append(increment)

    # The best motif score is deliberately unused: a single extreme score
    # is a weak proxy for crossover activity across an entire 10 Mb window.
    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.array([values[0]], dtype=np.float64),
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray([outputs], dtype=np.float64),
    }
