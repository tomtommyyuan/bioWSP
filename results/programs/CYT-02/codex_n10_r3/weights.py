"""Handwritten marker gates for the Levine 13-marker marrow panel.

All thresholds and penalties are explicit, manually selected heuristics.
Development confusion matrices informed manual revisions; no numerical fitting,
file access, or external state is used by build().
"""

import numpy as np


def build(features, classes):
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    hidden = []
    offsets = []
    basis = {}

    def ramp(name, marker, low, high):
        # A bounded evidence value: 0 below low, 1 above high.
        first = len(hidden)
        row = np.zeros(len(features))
        row[fi[marker]] = 1.0
        hidden.extend((row.copy(), row.copy()))
        offsets.extend((-low, -high))
        basis[name] = ((first, 1.0 / (high - low)),
                       (first + 1, -1.0 / (high - low)))

    marker_ranges = {'CD19': (0.15, 1.2), 'CD34': (0.8, 2.5),
                     'CD33': (0.5, 2.5), 'CD11b': (0.2, 1.3)}
    for marker in features:
        ramp(marker, marker, *marker_ranges.get(marker, (0.5, 2.5)))
    ramp('RAhigh', 'CD45RA', 1.6, 2.9)
    ramp('38high', 'CD38', 2.5, 4.0)
    ramp('38veryhigh', 'CD38', 5.5, 6.5)
    ramp('20high', 'CD20', 0.5, 1.3)
    ramp('11bhigh', 'CD11b', 1.8, 3.0)
    ramp('45high', 'CD45', 2.0, 3.5)
    ramp('123high', 'CD123', 2.5, 3.5)
    ramp('90low', 'CD90', 0.0, 0.8)
    ramp('38stem', 'CD38', 4.0, 5.0)
    ramp('38B', 'CD38', 3.75, 4.75)
    ramp('19exclude', 'CD19', 0.5, 2.5)
    ramp('33dim', 'CD33', 0.4, 1.8)
    ramp('4dim', 'CD4', 0.25, 1.5)
    ramp('45low', 'CD45', 0.3, 1.5)
    ramp('34dim', 'CD34', 0.6, 1.2)
    ramp('11bexclude', 'CD11b', 0.5, 2.5)
    ramp('19bright', 'CD19', 1.5, 3.0)
    ramp('123bright', 'CD123', 3.5, 4.5)
    # Bound aggregate signal so large outliers cannot override lineage gates.
    first = len(hidden)
    hidden.extend((np.ones(len(features)), np.ones(len(features))))
    offsets.extend((2.5, -7.5))
    basis['total'] = ((first, 0.1), (first + 1, -0.1))

    w0 = np.zeros((len(classes), len(features)))
    w2 = np.zeros((len(classes), len(hidden)))
    b = np.zeros(len(classes))

    def want(cls, key, target, weight):
        # Endpoint targets give a weighted absolute mismatch penalty.
        r = ci[cls]
        b[r] -= weight * target
        sign = weight if target == 1 else -weight
        for col, val in basis[key]:
            w2[r, col] += sign * val

    def signature(cls, positive=(), negative=(), weight=3.0):
        for key in positive:
            want(cls, key, 1, weight)
        for key in negative:
            want(cls, key, 0, weight)

    stem = ['HSC', 'MPP', 'CMP', 'GMP', 'MEP']
    b_cells = ['Pre-B_I', 'Pre-B_II', 'Immature_B',
               'Mature_CD38mid_B', 'Mature_CD38lo_B']
    t_cells = ['Naive_CD4+_T', 'Mature_CD4+_T',
               'Naive_CD8+_T', 'Mature_CD8+_T']
    myeloid = ['Myelocyte', 'CD11b-_Monocyte',
               'CD11bmid_Monocyte', 'CD11bhi_Monocyte']

    for cls in stem:
        signature(cls, negative=['CD3', '19exclude', '11bexclude'], weight=5)
        want(cls, '34dim' if cls == 'GMP' else 'CD34', 1, 10 if cls == 'GMP' else 5)
        want(cls, '45low', 1, 2)
    for cls in ['HSC', 'MPP']:
        signature(cls, negative=['38stem', 'CD45RA'], weight=3)
        want(cls, '90low', int(cls == 'HSC'), 2)
    for cls in ['CMP', 'GMP', 'MEP']:
        want(cls, '38high' if cls == 'GMP' else '38stem', 1, 3)
        want(cls, 'RAhigh' if cls == 'GMP' else 'CD45RA', int(cls == 'GMP'), 3)
        want(cls, 'CD123', int(cls == 'MEP'), 2)
    want('GMP', '45high', 0, 3)

    for cls in b_cells:
        signature(cls, negative=['CD3', '11bexclude'], weight=5)
        want(cls, 'CD33', 0, 3 if cls == 'Immature_B' else 5)
        want(cls, 'CD19', 1, 3 if cls == 'Immature_B' else 5)
        want(cls, '45low', 1, 2)
        want(cls, 'CD34', int(cls == 'Pre-B_I'), 4)
        want(cls, '20high', int(cls not in ['Pre-B_I', 'Pre-B_II', 'Immature_B']), 3)
        b[ci[cls]] += 0.7
    for cls in ['Pre-B_I', 'Pre-B_II']:
        want(cls, '38high', 1, 3)
    want('Immature_B', '38stem', 0, 3)
    want('Immature_B', 'CD45RA', 0, 1)
    want('Mature_CD38mid_B', '38B', 1, 3)
    want('Mature_CD38lo_B', '38B', 0, 3)
    signature('Plasma_cell', ['38veryhigh'], ['CD3', 'CD34', '11bexclude'], 5)
    want('Plasma_cell', 'CD20', 0, 3)
    want('Plasma_cell', '19bright', 1, 3)
    want('Plasma_cell', 'CD4', 0, 2)
    b[ci['Plasma_cell']] += 0.5

    for cls in t_cells:
        signature(cls, ['CD3', 'CD45'], ['19exclude', 'CD33', 'CD34'], 5)
        is_cd4 = 'CD4' in cls
        want(cls, 'CD4', int(is_cd4), 3)
        want(cls, 'CD8', int(not is_cd4), 3)
        want(cls, 'RAhigh', int(cls.startswith('Naive')), 3)

    signature('NK', ['CD45', 'CD45RA'], ['CD3', '19exclude', 'CD34', 'CD33', 'CD4'], 4)
    signature('Plasmacytoid_DC', ['123high', 'CD4', 'CD45RA'],
              ['CD3', '19exclude', 'CD34', '11bexclude'], 4)
    want('Plasmacytoid_DC', '123bright', 1, 2)
    b[ci['Plasmacytoid_DC']] += 0.5
    for cls in myeloid:
        signature(cls, negative=['CD3', '19exclude', 'CD34'], weight=5)
        if cls != 'Myelocyte':
            want(cls, '33dim', 1, 7)
            want(cls, '4dim', 1, 1)
            want(cls, '123high', 0, 2)
            want(cls, '45high', 1, 2 if cls == 'CD11b-_Monocyte' else 3)
    want('Myelocyte', '45low', 1, 4)
    want('Myelocyte', '45high', 0, 1)
    want('Myelocyte', 'CD33', 0, 1)
    want('Myelocyte', 'CD45RA', 0, 2)
    want('Myelocyte', '4dim', 0, 1)
    want('Myelocyte', 'CD11b', 0, 3)
    b[ci['Myelocyte']] += 1.5
    want('CD11b-_Monocyte', 'CD11b', 0, 3)
    want('CD11bmid_Monocyte', 'CD11b', 1, 3)
    want('CD11bmid_Monocyte', '11bhigh', 0, 3)
    want('CD11bhi_Monocyte', '11bhigh', 1, 3)

    for cls in ['Erythroblast', 'Megakaryocyte']:
        signature(cls, negative=['CD3', '19exclude', 'CD34', 'CD33', 'CD4', 'CD8'], weight=4)
        want(cls, '45low', 0, 4)
        # Compare total signal to 2.5, with bounded support for either class.
        want(cls, 'total', int(cls == 'Erythroblast'), 2)
        b[ci[cls]] += 1.0

    return {'W0': w0, 'b': b,
            'W1': np.asarray(hidden), 'b1': np.asarray(offsets), 'W2': w2}
