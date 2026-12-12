"""Fixed within-backbone sialylation contrasts for HCC versus cirrhosis.

Every coefficient is hand specified. No data access or parameter fitting is
performed. Composition labels do not establish glycan linkage or isomer.
"""

import numpy as np


# (HexNAc count, fucose count, contribution). Each contrasts two versus
# one sialic acid at fixed Hex(5), HexNAc and fucose composition.
# Ordinary biantennary families receive 75% of the weight, while putatively
# bisected families receive 25%. All eight peaks have 100% training detection.
PAIRS = ((4, 0, .75 * .60), (4, 1, .75 * .40),
         (5, 0, .25 * .40), (5, 1, .25 * .60))


def build(features, classes):
    if len(features) != 62 or len(set(features)) != 62:
        raise ValueError('Expected 62 distinct glycan composition names')
    if len(classes) != 2 or set(classes) != {'lc', 'hcc'}:
        raise ValueError('Expected the lc and hcc classes')

    idx = {feature: i for i, feature in enumerate(features)}
    pairs = np.zeros((len(PAIRS), len(features)), dtype=np.float64)
    amplitudes = np.array([p[2] for p in PAIRS], dtype=np.float64)
    for row, (n, f, _) in enumerate(PAIRS):
        backbone = f'Hex(5)HexNAc({n})' + (f'dHex({f})' if f else '')
        pairs[row, idx[backbone + 'NeuAc[+13.0316](2)']] = 1.0
        pairs[row, idx[backbone + 'NeuAc[+13.0316](1)']] = -1.0

    # Symmetric class logits yield the intended score as hcc minus lc.
    class_sign = np.array([1.0 if c == 'hcc' else -1.0 for c in classes])
    w0 = np.outer(class_sign / 2.0, amplitudes @ pairs)
    # This supplied prevalence prior affects only the zero-score threshold.
    # It does not calibrate probabilities or change the patient ranking.
    b = class_sign * (np.log(310.0 / 112.0) / 2.0)
    return {'W0': w0, 'b': b}
