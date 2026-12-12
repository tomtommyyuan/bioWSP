"""Hand-written immunophenotype rules; no data or fitting is used."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    # Two ReLUs implement a bounded, graded marker-positivity gate.
    gates = {
        'CD34': ('CD34', 0.8, 2.0),
        'CD34B': ('CD34', 1.0, 2.2),
        'CD38': ('CD38', 1.3, 2.5),
        'CD38B': ('CD38', 3.0, 5.0),
        'CD38hi': ('CD38', 4.8, 5.8),
        'CD123': ('CD123', 1.6, 2.6),
        'CD123hi': ('CD123', 1.0, 2.5),
        'CD19': ('CD19', 0.8, 2.0),
        'CD19lo': ('CD19', 0.2, 0.8),
        'CD22': ('CD22', 0.5, 1.5),
        'CD22hi': ('CD22', 1.5, 3.5),
        'CD20': ('CD20', 1.0, 3.0),
        'CD3': ('CD3', 1.0, 2.5),
        'CD4': ('CD4', 1.0, 2.5),
        'CD8': ('CD8', 1.0, 2.5),
        'CD7': ('CD7', 1.0, 2.5),
        'CD16': ('CD16', 0.5, 2.0),
        'CD14': ('CD14', 1.0, 2.5),
        'CD64': ('CD64', 0.5, 1.5),
        'CD33': ('CD33', 0.5, 1.5),
        'CD13': ('CD13', 1.0, 2.5),
        'CD11b': ('CD11b', 1.0, 2.5),
        'CD11c': ('CD11c', 1.0, 2.5),
        'HLA-DR': ('HLA-DR', 1.5, 3.0),
        'CD45RA': ('CD45RA', 1.0, 2.5),
    }
    gate_idx = {name: i for i, name in enumerate(gates)}
    h = 2 * len(gates)
    w1 = np.zeros((h, len(features)))
    b1 = np.zeros(h)
    for name, (marker, low, high) in gates.items():
        j = 2 * gate_idx[name]
        w1[j:j + 2, idx[marker]] = 1.0 / (high - low)
        b1[j] = -low / (high - low)
        b1[j + 1] = -high / (high - low)

    w0 = np.zeros((len(classes), len(features)))
    w2 = np.zeros((len(classes), h))
    bias = np.zeros(len(classes))

    def rule(name, intercept, *parts):
        row = classes.index(name)
        bias[row] = intercept
        for part in parts:
            for marker, weight in part.items():
                j = 2 * gate_idx[marker]
                w2[row, j] += weight
                w2[row, j + 1] -= weight

    progenitor = {'CD34': 9.5, 'CD19lo': -5, 'CD19': -1,
                  'CD3': -4, 'CD14': -3}
    rule('CD34+CD38lo_HSCs', -2, progenitor,
         {'CD38': -3, 'CD64': -2, 'CD11b': -1})
    rule('CD34+CD38+CD123-_HSPCs', -5, progenitor,
         {'CD38': 3, 'CD123': -2})
    rule('CD34+CD38+CD123+_HSPCs', -7, progenitor,
         {'CD38': 3, 'CD123': 2})

    bcell = {'CD19': 6, 'CD19lo': 3, 'CD22': 1, 'CD3': -3, 'CD14': -2,
             'CD7': -2, 'CD64': -2}
    rule('Pro_B_cells', -7.9, bcell,
         {'CD34B': 5, 'CD19lo': 2, 'CD20': -3, 'CD38': 1,
          'CD38B': 3.5, 'CD22hi': -1})
    rule('Pre_B_cells', -3, bcell,
         {'CD34': -3, 'CD20': -3, 'CD38B': 7})
    rule('Mature_B_cells', -2.7, bcell,
         {'CD34': -3, 'CD20': 3, 'CD38B': -7, 'CD22hi': 0.75})
    rule('Plasma_B_cells', -0.5,
         {'CD38hi': 15, 'CD19': 1.5, 'CD20': -3, 'CD34': -4,
          'CD3': -4, 'CD14': -4, 'HLA-DR': -6, 'CD45RA': -3, 'CD7': -8})

    tcell = {'CD3': 6, 'CD7': 1, 'CD19': -3, 'CD14': -2}
    rule('CD4_T_cells', 0, tcell, {'CD4': 3, 'CD8': -1})
    rule('CD8_T_cells', 0, tcell, {'CD8': 3, 'CD4': -1})
    nkcell = {'CD7': 6, 'CD3': -5, 'CD19': -4, 'CD34': -3,
              'CD14': -2, 'HLA-DR': -1, 'CD8': 1}
    rule('CD16-_NK_cells', 1, nkcell, {'CD16': -2})
    rule('CD16+_NK_cells', -1, nkcell, {'CD16': 2})

    rule('pDCs', -1,
         {'CD123hi': 6, 'HLA-DR': 2, 'CD4': 1, 'CD34': -5,
          'CD3': -3, 'CD19': -3, 'CD14': -5, 'CD11c': -3,
          'CD64': -3, 'CD33': -1.5, 'CD11b': -2, 'CD13': -2})
    rule('Monocytes', 0,
         {'CD14': 4, 'CD64': 2, 'CD33': 2, 'CD11b': 1, 'CD11c': 1,
          'CD3': -2, 'CD19': -3, 'CD34': -2})
    rule('Basophils', 0,
         {'CD123hi': 6, 'HLA-DR': -4, 'CD33': 1, 'CD11b': 1,
          'CD34': -3, 'CD3': -4, 'CD19': -3, 'CD14': -2,
          'CD64': -2, 'CD11c': -2})
    return {'W0': w0, 'b': bias, 'W1': w1, 'b1': b1, 'W2': w2}
