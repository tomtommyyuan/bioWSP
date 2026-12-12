"""Hand-written heart-murmur evidence with bounded local reinforcement."""

import numpy as np


def build(features, classes):
    """Return deterministic numpy arrays; all coefficients are hand specified.

    For each site let r be the acoustic evidence and m the standardized mask.
    The score is -1.2 + sum(r + clip(r + 4*(m-recorded), 0, 4)) / 8.
    Two ReLUs per site implement the clipped local contribution exactly.
    """
    idx = {name: i for i, name in enumerate(features)}
    present = classes.index('murmur_present')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    rows, offsets, outputs = [], [], []
    # Sustained sound and cardiac-cycle repetition carry the primary evidence.
    # A smaller spectral term favors low/mid-frequency turbulent flow while
    # discounting very low-frequency motion and high-frequency ambient noise.
    cues = {
        'envelope_autocorrelation_0p25_1p5_s': 1.00,
        'envelope_coefficient_of_variation': -1.00,
        'power_fraction_120_200_hz': 0.20,
        'power_fraction_200_400_hz': 0.10,
        'power_fraction_20_60_hz': -0.20,
        'power_fraction_400_800_hz': -0.10,
        'power_fraction_60_120_hz': 0.20,
    }
    # Standardized recorded-mask levels supplied in TASK.md, not fitted.
    recorded = {'AV': 0.40, 'PV': 0.43, 'TV': 0.48, 'MV': 0.28}
    for site in ('AV', 'PV', 'TV', 'MV'):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in cues.items():
            row[idx[site + '__' + name]] = value
        W0[present] += row / 8.0
        # A murmur may be loud at one location only. Add positive local
        # evidence, with its reinforcement capped to limit artifact influence.
        # At the imputed missing-site medians, the mask disables this branch.
        row[idx[site + '__recorded_mask']] = 4.0
        for threshold, output in ((0.0, 1.0), (4.0, -1.0)):
            rows.append(row.copy())
            offsets.append(-4.0 * recorded[site] - threshold)
            outputs.append(output / 8.0)
    # Approximate prior log odds from TASK.md; irrelevant to ranking.
    b[present] = -1.2
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[present] = outputs
    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(rows),
        'b1': np.array(offsets, dtype=np.float64),
        'W2': W2,
    }
