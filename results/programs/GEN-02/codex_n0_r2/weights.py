"""Hand-specified prior for detected male crossover density; no fitting."""

import numpy as np


def build(features, classes):
    """Return a positive, piecewise-linear two-component density model."""
    if len(features) != 8 or len(classes) != 1:
        raise ValueError("Expected eight reference features and one target")
    idx = {name: i for i, name in enumerate(features)}

    def direction(coefficients):
        result = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            result[idx[name]] = coefficient
        return result

    # Coefficients are manual changes in a log-density index per input SD.
    # GC is a broad-scale correlate; motif abundance is much weaker evidence.
    # The maximum of thousands of motif scores receives zero weight.
    background = direction({
        "gc_fraction": 0.30,
        "cpg_obs_exp": 0.045,
        "prdm9_motif_hits_per_mb": 0.020,
        "prdm9_max_relative_score": 0.0,
        "chromosome_length_mb": -0.15,
        "distance_to_nearest_chromosome_end_mb": 0.0,
        "non_gap_fraction": 0.025,
        "unique100_fraction": 0.060,
    })

    # Male crossover enrichment decays strongly with distance from an end.
    # Sequence context has a smaller effect on this terminal component.
    terminal = direction({
        "gc_fraction": 0.22,
        "cpg_obs_exp": 0.030,
        "prdm9_motif_hits_per_mb": 0.015,
        "prdm9_max_relative_score": 0.0,
        "chromosome_length_mb": -0.05,
        "distance_to_nearest_chromosome_end_mb": -1.60,
        "non_gap_fraction": 0.025,
        "unique100_fraction": 0.060,
    })

    # Fixed exponential interpolation, expressed exactly as ReLU hinges.
    # This is an analytic construction, not a fit to synthetic or real data.
    # Constant left tails and linear right tails keep extrapolation controlled.
    knots = np.array([
        -7.0, -6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5,
        -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0,
        3.5, 4.0,
    ], dtype=np.float64)
    values = np.exp(knots)
    slopes = np.diff(values) / np.diff(knots)
    slope_changes = np.diff(np.concatenate(([0.0], slopes)))

    hidden_weights = []
    hidden_biases = []
    output_weights = []
    intercept = 0.0
    # Approximate events per sperm per reference Mb. At x=0 these sum to
    # 0.0064, a plausible central scale, without empirical calibration.
    for vector, amplitude in ((background, 0.0048), (terminal, 0.0016)):
        intercept += amplitude * values[0]
        for knot, change in zip(knots[:-1], slope_changes):
            hidden_weights.append(vector.copy())
            hidden_biases.append(-knot)
            output_weights.append(amplitude * change)

    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.stack(hidden_weights),
        "b1": np.array(hidden_biases, dtype=np.float64),
        "W2": np.array([output_weights], dtype=np.float64),
    }
