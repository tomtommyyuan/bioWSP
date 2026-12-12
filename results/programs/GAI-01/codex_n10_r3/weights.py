"""Hand-written gait rules; no data access or parameter estimation."""

import numpy as np


# These ten hypotheses are specified before any development evaluation.
# Per-foot entries: stride duration, stride CV, stance fraction, peak force,
# force IQR. The last two entries weight the supplied asymmetry features.
RECIPES = {
    'balanced_linear': (-0.15, 0.60, 0.45, -0.15, -0.10, 0.20, 0.25),
    'balanced_bounded': (-0.15, 0.60, 0.45, -0.15, -0.10, 0.20, 0.25),
    'rhythm': (-0.10, 0.90, 0.20, -0.05, 0.00, 0.30, 0.15),
    'support': (-0.10, 0.20, 0.90, -0.10, -0.05, 0.10, 0.30),
    'force': (-0.15, 0.30, 0.30, -0.60, -0.25, 0.10, 0.20),
    'cadence': (-0.65, 0.30, 0.35, -0.10, -0.05, 0.15, 0.15),
    'slowness': (0.35, 0.40, 0.45, -0.10, -0.05, 0.15, 0.20),
    'core_signs': (0.00, 0.60, 0.60, 0.00, 0.00, 0.30, 0.30),
    'bilateral': (-0.15, 0.60, 0.45, -0.15, -0.10, 0.20, 0.25),
    'unilateral': (-0.15, 0.60, 0.45, -0.15, -0.10, 0.20, 0.25),
}

MODEL_NAME = 'slowness'


def build(features, classes):
    """Construct class logits using fixed physiological rules."""
    idx = {name: i for i, name in enumerate(features)}
    control = classes.index('control')
    patient = classes.index('parkinsons')
    recipe = RECIPES[MODEL_NAME]
    score_weights = np.zeros(len(features), dtype=float)
    suffixes = (
        'stride_mean_s', 'stride_cv', 'stance_fraction',
        'normalized_force_p95', 'normalized_force_iqr',
    )
    for side in ('left', 'right'):
        for suffix, weight in zip(suffixes, recipe[:5]):
            score_weights[idx[side + '_' + suffix]] = weight
    score_weights[idx['stride_time_asymmetry']] = recipe[5]
    score_weights[idx['stance_fraction_asymmetry']] = recipe[6]

    w0 = np.zeros((len(classes), len(features)), dtype=float)
    w0[patient] = score_weights / 2.0
    w0[control] = -score_weights / 2.0
    bias = np.zeros(len(classes), dtype=float)
    # Approximate training prior log odds, log(58/41); irrelevant to AUROC.
    bias[patient] = 0.175
    bias[control] = -0.175
    result = {'W0': w0, 'b': bias}

    hidden_rows, hidden_biases, hidden_score_weights = [], [], []
    if MODEL_NAME not in ('balanced_linear', 'bilateral', 'unilateral'):
        # clip(x, -2, 2) = x - relu(x - 2) + relu(-x - 2).
        # Extreme gait estimates can reflect irregular detection or turns;
        # bound their influence without erasing moderately abnormal values.
        for j, weight in enumerate(score_weights):
            if weight == 0.0:
                continue
            row = np.zeros(len(features), dtype=float)
            row[j] = 1.0
            hidden_rows.extend((row, -row))
            hidden_biases.extend((-2.0, -2.0))
            hidden_score_weights.extend((-weight, weight))
    elif MODEL_NAME in ('bilateral', 'unilateral'):
        # A lower-side rule requires bilateral abnormalities; an upper-side
        # rule retains asymmetric disease. Both preserve the equal-side score.
        direction = -1.0 if MODEL_NAME == 'bilateral' else 1.0
        for suffix, weight in (('stride_cv', recipe[1]),
                               ('stance_fraction', recipe[2])):
            row = np.zeros(len(features), dtype=float)
            row[idx['left_' + suffix]] = 1.0
            row[idx['right_' + suffix]] = -1.0
            hidden_rows.extend((row, -row))
            hidden_biases.extend((0.0, 0.0))
            hidden_score_weights.extend((direction * weight, direction * weight))

    if hidden_rows:
        hidden_score_weights = np.asarray(hidden_score_weights, dtype=float)
        w2 = np.zeros((len(classes), len(hidden_rows)), dtype=float)
        w2[patient] = hidden_score_weights / 2.0
        w2[control] = -hidden_score_weights / 2.0
        result.update(W1=np.asarray(hidden_rows),
                      b1=np.asarray(hidden_biases), W2=w2)
    return result
