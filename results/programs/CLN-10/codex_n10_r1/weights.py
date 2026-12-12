"""Hand-specified breast-cancer five-year mortality ranking model.

All coefficients are clinical priors; build does not access data or fit parameters.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=float)
    hidden, offsets, outputs = [], [], []

    def linear(name, value):
        w[idx[name]] += value

    def hinge(terms, threshold, value):
        row = np.zeros(len(features), dtype=float)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden.append(row)
        offsets.append(-threshold)
        outputs.append(value)

    # Age contributes both cancer prognosis and competing mortality. The
    # training scale puts approximately 65, 75 and 80 years near .3, 1, 1.4.
    linear('age_years', 0.22)
    hinge({'age_years': 1.0}, 0.30, 0.30)
    hinge({'age_years': 1.0}, 1.00, 0.35)
    hinge({'age_years': -1.0}, 1.50, 0.12)

    # Increasing tumour burden, with diminishing increments at extreme sizes.
    linear('tumor_size_mm', 0.42)
    hinge({'tumor_size_mm': 1.0}, 0.70, -0.18)
    hinge({'tumor_size_mm': 1.0}, 2.00, -0.14)

    # Zero nodes is z=-.48. Approximate a concave log(1+node count) effect:
    # the first few positive nodes have the greatest prognostic increment.
    linear('positive_nodes', 1.15)
    hinge({'positive_nodes': 1.0}, -0.25, -0.30)
    hinge({'positive_nodes': 1.0}, 0.20, -0.40)
    hinge({'positive_nodes': 1.0}, 1.00, -0.22)
    hinge({'positive_nodes': 1.0}, 2.50, -0.13)
    linear('histologic_grade', 0.23)

    # Receptor indicators and expression each receive modest weight because
    # the measurements overlap. ER/PR and luminal differentiation are favorable.
    linear('er_positive', -0.13)
    linear('pr_positive', -0.10)
    linear('her2_positive', 0.12)
    linear('expr_ESR1', -0.0825)
    linear('expr_PGR', -0.0825)
    linear('expr_BCL2', -0.15)
    linear('expr_SCUBE2', -0.0525)
    linear('expr_BAG1', -0.09)
    linear('expr_ERBB2', 0.0525)
    linear('expr_GRB7', 0.0825)

    # A small panel average reduces dependence on any single proliferation
    # transcript. Stromal invasion contributes additional adverse evidence.
    for name in ('MKI67', 'AURKA', 'BIRC5', 'CCNB1', 'MYBL2'):
        linear('expr_' + name, 0.075)
    linear('expr_MMP11', 0.15)
    linear('expr_CD68', 0.0375)
    linear('expr_GSTM1', -0.0375)

    # Proliferation distinguishes luminal A-like from luminal B-like tumors;
    # among already highly proliferative ER-negative tumors it is less useful.
    proliferation = {'expr_' + name: 0.2 for name in
                     ('MKI67', 'AURKA', 'BIRC5', 'CCNB1', 'MYBL2')}
    hinge(proliferation, 0.50, -0.20)
    luminal_proliferation = dict(proliferation)
    luminal_proliferation['er_positive'] = 1.0
    hinge(luminal_proliferation, 0.55, 0.15)

    # Median-filled missing measurements do not imply absence of disease.
    linear('missing__tumor_size_mm', 0.06)
    linear('missing__positive_nodes', 0.25)
    linear('missing__histologic_grade', -0.08)

    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    W2 = np.zeros((len(classes), len(hidden)), dtype=float)
    death = classes.index('died_within_5y')
    W0[death] = w
    b[death] = -1.35
    W2[death] = outputs
    return {'W0': W0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': W2}
