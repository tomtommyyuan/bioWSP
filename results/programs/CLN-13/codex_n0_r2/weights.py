import numpy as np


def build(features, classes):
    """Hand-set conditional change in FEV1, in mL; no fitting or external state."""
    idx = {name: i for i, name in enumerate(features)}
    rows = []
    biases = []
    output_weights = []
    intercept = 143.0

    def bounded_effect(coefficients, offset, lower, upper, scale):
        # scale * clip(coefficients @ x + offset, lower, upper),
        # represented exactly by two ReLUs and an intercept adjustment.
        nonlocal intercept
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        rows.extend((row.copy(), row.copy()))
        biases.extend((offset - lower, offset - upper))
        output_weights.extend((scale, -scale))
        intercept += scale * lower

    # A single obstruction score avoids assigning full independent effects
    # to three strongly related descriptions of expiratory obstruction.
    # Center it at the supplied marginal training medians. Positive means
    # lower FEV1/FVC, lower FEV1 relative to FVC, or lower mid-expiratory flow.
    bounded_effect(
        {
            "baseline_fev1_fvc": -0.55,
            "baseline_fvc_ml": 0.30,
            "baseline_fev1_ml": -0.30,
            "baseline_fef25_75_ml_s": -0.15,
        },
        offset=0.55 * 0.15 - 0.15 * 0.15,
        lower=-1.25,
        upper=2.0,
        scale=60.0,
    )

    # Measured FVC provides a modest absolute-volume adjustment. Center and
    # bounds use the supplied median and 1st/99th percentile standardized FVC.
    bounded_effect(
        {"baseline_fvc_ml": 1.0},
        offset=0.02,
        lower=-1.94 + 0.02,
        upper=2.33 + 0.02,
        scale=22.0,
    )

    # At similar obstruction, older adults more often have a fixed component.
    bounded_effect(
        {"age_years": 1.0},
        offset=-0.16,
        lower=-1.86 - 0.16,
        upper=1.61 - 0.16,
        scale=-20.0,
    )

    # Wheeze is weak evidence for reversible narrowing: only +24 mL for yes.
    bounded_effect(
        {"wheeze_past_year": 1.0},
        offset=0.54,
        lower=0.0,
        upper=1.86 + 0.54,
        scale=10.0,
    )

    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.array(biases, dtype=np.float64),
        "W2": np.array([output_weights], dtype=np.float64),
    }
