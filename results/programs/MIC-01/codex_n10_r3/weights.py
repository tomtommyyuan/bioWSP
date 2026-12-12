import numpy as np


# Hand-assigned evidence strengths, not estimated from sample data.
# Each tuple is (MetaPhlAn3 species, weight, cap on log10(a + 1e-5) + 5).
# The cap emphasizes detection across species over a single abundant species.
CAP = 0.75
INTERCEPT = -2.0
MARKERS = (
    ('Fusobacterium_nucleatum', 2.40, CAP),
    ('Parvimonas_micra', 2.20, CAP),
    ('Peptostreptococcus_stomatis', 2.00, CAP),
    ('Porphyromonas_asaccharolytica', 1.60, CAP),
    ('Solobacterium_moorei', 1.60, CAP),
    ('Gemella_morbillorum', 1.20, CAP),
    ('Peptostreptococcus_anaerobius', 1.10, CAP),
    ('Fusobacterium_ulcerans', 1.00, CAP),
    ('Porphyromonas_uenonis', 0.90, CAP),
    ('Fusobacterium_periodonticum', 0.65, CAP),
    ('Porphyromonas_gingivalis', 0.45, CAP),
    ('Fusobacterium_varium', 0.35, CAP),
    # Lower weights for less specific, more widely carried gut organisms.
    ('Hungatella_hathewayi', 0.425, CAP),
    ('Clostridium_symbiosum', 0.450, CAP),
    ('Clostridium_bolteae', 0.225, CAP),
    ('Clostridium_citroniae', 0.125, CAP),
    ('Clostridium_hylemonae', 0.125, CAP),
    ('Bacteroides_fragilis', 0.125, CAP),
    ('Atopobium_parvulum', 0.50, CAP),
    ('Dialister_pneumosintes', 0.40, CAP),
    ('Prevotella_intermedia', 0.50, CAP),
    ('Streptococcus_gallolyticus', 0.45, CAP),
    ('Campylobacter_showae', 0.25, CAP),
    ('Selenomonas_sputigena', 0.30, CAP),
    # Weaker evidence from associated oral/ecological companion species.
    ('Porphyromonas_endodontalis', 0.70, CAP),
    ('Tannerella_forsythia', 0.35, CAP),
    ('Filifactor_alocis', 0.35, CAP),
    ('Streptococcus_anginosus_group', 0.50, CAP),
    ('Campylobacter_rectus', 0.30, CAP),
    ('Campylobacter_concisus', 0.20, CAP),
    ('Prevotella_nigrescens', 0.30, CAP),
    ('Prevotella_oris', 0.20, CAP),
    ('Slackia_exigua', 0.25, CAP),
    ('Eubacterium_nodatum', 0.20, CAP),
    ('Gemella_haemolysans', 0.25, CAP),
    ('Gemella_sanguinis', 0.20, CAP),
    ('Fusobacterium_mortiferum', 0.35, CAP),
)


def build(features, classes):
    """Compile a deterministic, hand-written capped log-abundance score.

    On the specified input domain x >= -5, the score is
        INTERCEPT + sum(weight * min(x_species + 5, cap)).
    One ReLU per marker implements the upper cap through the skip layer.
    Neither diversity feature receives a weight.
    """
    idx = {f.split('|')[-1]: i for i, f in enumerate(features)}
    crc = classes.index('CRC')
    active = [(idx['s__' + name], weight, cap)
              for name, weight, cap in MARKERS if 's__' + name in idx]
    if not 1 <= len(active) <= 64:
        raise ValueError('Expected between 1 and 64 available marker species')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((len(active), len(features)), dtype=np.float64)
    b1 = np.zeros(len(active), dtype=np.float64)
    W2 = np.zeros((len(classes), len(active)), dtype=np.float64)
    b[crc] = INTERCEPT
    for h, (i, weight, cap) in enumerate(active):
        W0[crc, i] += weight
        b[crc] += 5.0 * weight
        W1[h, i] = 1.0
        b1[h] = 5.0 - cap
        W2[crc, h] = -weight
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
