"""Hand-specified breast-cancer five-year mortality ranking model."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index('died_within_5y')
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    bias[death] = -1.5  # Only ranking is evaluated; this is not calibration.

    # Per standardized unit. Correlated expression genes share a group weight.
    linear = {
        'age_years': 0.25,
        'tumor_size_mm': 0.50,
        'positive_nodes': 1.425,
        'histologic_grade': 0.20,
        'er_positive': -0.10,
        'pr_positive': -0.10,
        'her2_positive': 0.13,
        'expr_ERBB2': 0.04,
        'expr_ESR1': -0.06,
        'expr_PGR': -0.06,
        'expr_MKI67': 0.08,
        'expr_AURKA': 0.10,
        'expr_BIRC5': 0.07,
        'expr_CCNB1': 0.08,
        'expr_MYBL2': 0.07,
        'expr_BCL2': -0.12,
        'expr_SCUBE2': -0.04,
        'expr_BAG1': -0.05,
        'expr_MMP11': 0.10,
        'expr_CD68': 0.025,
        'expr_GSTM1': -0.025,
        'expr_GRB7': 0.04,
        # Median-filled unknown nodes should not imply known node-negative disease.
        'missing__tumor_size_mm': 0.10,
        'missing__positive_nodes': 0.50,
        'missing__histologic_grade': -0.15,
    }
    # Shared scale for the hand-specified expression-group contributions.
    for name in linear:
        if name.startswith('expr_'):
            linear[name] *= 1.50
    for name, value in linear.items():
        w0[death, idx[name]] = value

    hidden, offsets, output = [], [], []

    def hinge(name, threshold, coefficient, direction=1.0):
        row = np.zeros(len(features), dtype=float)
        row[idx[name]] = direction
        hidden.append(row)
        offsets.append(-direction * threshold)
        output.append(coefficient)

    # Increasing all-cause mortality at older ages, and a small young-age term.
    hinge('age_years', 0.50, 0.50)
    hinge('age_years', 1.40, 0.35)
    hinge('age_years', -1.40, 0.12, direction=-1.0)
    # Node count and tumour size have diminishing marginal effects.
    hinge('positive_nodes', 0.40, -0.75)
    hinge('positive_nodes', 1.50, -0.345)
    hinge('positive_nodes', 3.00, -0.18)
    hinge('tumor_size_mm', 1.00, -0.25)
    hinge('tumor_size_mm', 2.50, -0.15)

    # Cap the proliferation contribution at a group score of +0.50.
    # Prognostic discrimination can flatten at high proliferation, where
    # molecular subtype and treatment sensitivity also influence outcomes.
    proliferation = np.zeros(len(features), dtype=float)
    for name, value in {'expr_MKI67': 0.20, 'expr_AURKA': 0.25,
                        'expr_BIRC5': 0.175, 'expr_CCNB1': 0.20,
                        'expr_MYBL2': 0.175}.items():
        proliferation[idx[name]] = value
    hidden.append(proliferation)
    offsets.append(-0.50)
    output.append(-0.60)

    w2 = np.zeros((len(classes), len(hidden)), dtype=float)
    w2[death] = output
    return {'W0': w0, 'b': bias, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': w2}
