"""Hand-set CRC microbiome score; no training or sample-dependent construction."""

import numpy as np


# Each entry is (species, signed maximum contribution, lower log abundance,
# upper log abundance). Every constant is hand chosen. An oral marker saturates
# near relative abundance 2.16e-5, emphasizing detection across several species.
# Common gut enrichment and depletion markers have gentler, wider ramps.
MARKERS = (
    ('Fusobacterium_nucleatum', 3.0, -5.0, -4.5),
    ('Parvimonas_micra', 3.0, -5.0, -4.5),
    ('Peptostreptococcus_stomatis', 3.0, -5.0, -4.5),
    ('Porphyromonas_asaccharolytica', 2.5, -5.0, -4.5),
    ('Gemella_morbillorum', 2.0, -5.0, -4.5),
    ('Solobacterium_moorei', 1.75, -5.0, -4.5),
    ('Peptostreptococcus_anaerobius', 1.25, -5.0, -4.5),
    ('Porphyromonas_endodontalis', 1.1, -5.0, -4.5),
    ('Clostridium_symbiosum', 0.75, -4.5, -2.0),
    ('Hungatella_hathewayi', 0.6, -4.5, -2.0),
    ('Clostridium_bolteae', 0.375, -4.5, -2.0),
    ('Faecalibacterium_prausnitzii', -0.35, -4.0, -1.5),
    ('Eubacterium_rectale', -0.3, -4.0, -1.5),
    ('Roseburia_intestinalis', -0.25, -4.0, -1.5),
    ('Roseburia_hominis', -0.25, -4.0, -1.5),
    ('Roseburia_inulinivorans', -0.15, -4.0, -1.5),
    ('Eubacterium_eligens', -0.25, -4.0, -1.5),
    ('Anaerostipes_hadrus', -0.15, -4.0, -1.5),
    ('Coprococcus_comes', -0.15, -4.0, -1.5),
    ('Coprococcus_catus', -0.1, -4.0, -1.5),
    ('Butyrivibrio_crossotus', -0.1, -4.0, -1.5),
)

# A fixed operating point, not a calibrated probability or fitted intercept.
# This additive offset has no effect on the AUROC objective.
SCORE_OFFSET = -0.5


def build(features, classes):
    """Return fixed arrays implementing sums of capped log-abundance ramps."""
    idx = {feature.split('|')[-1]: i for i, feature in enumerate(features)}
    crc = classes.index('CRC')
    control = classes.index('control')
    n = len(features)
    active = [entry for entry in MARKERS if 's__' + entry[0] in idx]
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    w1 = np.zeros((2 * len(active), n), dtype=np.float64)
    b1 = np.zeros(2 * len(active), dtype=np.float64)
    w2 = np.zeros((len(classes), 2 * len(active)), dtype=np.float64)
    for j, (species, contribution, lower, upper) in enumerate(active):
        k = idx['s__' + species]
        slope = contribution / (upper - lower)
        w1[2 * j, k] = 1.0
        w1[2 * j + 1, k] = 1.0
        b1[2 * j] = -lower
        b1[2 * j + 1] = -upper
        w2[crc, 2 * j] = slope / 2.0
        w2[crc, 2 * j + 1] = -slope / 2.0
        w2[control, 2 * j] = -slope / 2.0
        w2[control, 2 * j + 1] = slope / 2.0
    bias[crc] = SCORE_OFFSET / 2.0
    bias[control] = -SCORE_OFFSET / 2.0
    return {'W0': w0, 'b': bias, 'W1': w1, 'b1': b1, 'W2': w2}
