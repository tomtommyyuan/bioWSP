"""Hand-written immunophenotype scores; no fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    # A bounded positive-marker response avoids letting a single very bright
    # channel overwhelm the presence or absence of other lineage markers.
    ranges = {
        'CD34': (0.5, 2.5), 'CD38': (1.0, 4.0),
        'CD123': (0.5, 2.5), 'CD3': (0.5, 3.0),
        'CD4': (0.5, 3.0), 'CD8': (0.5, 3.0),
        'CD7': (0.5, 3.0), 'CD19': (0.5, 2.0),
        'CD20': (0.5, 3.0), 'CD22': (0.5, 3.0),
        'CD14': (0.5, 3.0), 'CD64': (0.5, 3.0),
        'CD33': (0.5, 3.0), 'CD11b': (0.5, 3.0),
        'CD11c': (0.5, 3.0), 'CD16': (0.5, 3.0),
        'HLA-DR': (1.25, 3.25), 'CD133': (0.5, 2.5),
        'CD117': (0.5, 2.5), 'Flt3': (0.5, 2.5),
        'CD38_bright': (4.75, 6.0), 'CD38_B': (2.0, 5.0),
        'CD123_high': (2.1, 2.5),
        'CD34_B': (0.75, 2.5),
    }
    keys = list(ranges)
    ki = {name: i for i, name in enumerate(keys)}
    coeff = np.zeros((len(classes), len(keys)))
    b = np.zeros(len(classes))

    def score(name, bias, **markers):
        row = ci[name]
        b[row] = bias
        for marker, value in markers.items():
            coeff[row, ki[marker]] = value

    progenitor_exclusions = dict(CD19=-10, CD3=-4, CD14=-3, CD16=-2,
                                  CD64=-2, CD11b=-1)
    # Match the envelope of the two CD123 progenitor scores in the HSC
    # score, so the HSC/progenitor decision depends on CD38, not CD123.
    score('CD34+CD38lo_HSCs', -0.5, CD34=6, CD38=-3,
          CD123=-2, CD123_high=0.8,
          CD133=1, CD117=0.5, **progenitor_exclusions)
    score('CD34+CD38+CD123-_HSPCs', -2.5, CD34=6, CD38=3,
          CD123=-2, CD133=1, CD117=0.5, **progenitor_exclusions)
    score('CD34+CD38+CD123+_HSPCs', -5.7, CD34=6, CD38=3,
          CD123=2, CD133=1, CD117=0.5, **progenitor_exclusions)

    b_exclusions = dict(CD3=-4, CD14=-3, CD16=-1, CD33=-1, CD64=-1,
                        CD11b=-2, CD11c=-1, CD7=-1, CD123=-1)
    score('Pro_B_cells', -2.25, CD19=5, CD34_B=4, CD38_B=3,
          CD22=1, CD20=-3, CD133=-1, CD117=-0.5, **b_exclusions)
    score('Pre_B_cells', 0, CD19=5, CD34=-3, CD38_B=3,
          CD22=1, CD20=-1, **b_exclusions)
    score('Mature_B_cells', 2, CD19=5, CD34=-3, CD38_B=-3,
          CD22=1, CD20=0.5, **b_exclusions)
    score('Plasma_B_cells', -3.75, CD38_bright=14, CD38=1, CD19=0,
          CD20=-2, CD34=-3, CD3=-4, CD14=-2, CD16=-3,
          CD7=-6, CD22=-1)

    t_exclusions = dict(CD19=-3, CD34=-3, CD14=-3, CD123=-1)
    score('CD4_T_cells', -1.5, CD3=6, CD4=4, CD8=-2, **t_exclusions)
    score('CD8_T_cells', -2, CD3=6, CD8=4, CD4=-2, **t_exclusions)
    nk_shared = dict(CD7=5, CD8=1, CD11b=1, CD3=-4,
                     CD19=-3, CD34=-3, CD14=-3, CD123=-2)
    score('CD16-_NK_cells', 0, CD16=-2, **nk_shared)
    score('CD16+_NK_cells', -1.5, CD16=3, **nk_shared)

    score('pDCs', -2, CD123=4, CD4=1, Flt3=1, CD34=-7,
          CD19=-4, CD3=-4, CD14=-4, CD11c=-3, CD16=-1,
          CD33=-1, CD11b=-1, CD64=-2,
          **{'HLA-DR': 3})
    score('Monocytes', 0, CD14=4, CD64=2, CD33=2, CD11b=1,
          CD11c=1, CD3=-3, CD19=-3, CD34=-3, **{'HLA-DR': 1})
    score('Basophils', -1, CD123=5, CD33=1, CD11b=1, CD34=-4,
          CD3=-4, CD19=-4, CD14=-3, CD16=-1, **{'HLA-DR': -4})

    h = 2 * len(keys)
    w1 = np.zeros((h, len(features)))
    b1 = np.zeros(h)
    w2 = np.zeros((len(classes), h))
    for j, name in enumerate(keys):
        lo, hi = ranges[name]
        marker = name.split('_')[0]
        w1[2*j:2*j+2, idx[marker]] = 1.0
        b1[2*j:2*j+2] = [-lo, -hi]
        w2[:, 2*j] = coeff[:, j] / (hi-lo)
        w2[:, 2*j+1] = -coeff[:, j] / (hi-lo)
    return {'W0': np.zeros((len(classes), len(features))), 'b': b,
            'W1': w1, 'b1': b1, 'W2': w2}
