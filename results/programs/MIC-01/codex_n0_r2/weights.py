"""A hand-specified, additive CRC score; no learned parameters or data access."""

import numpy as np


# Each tuple is (species, maximum score contribution, lower knot, upper knot).
# Knots are in the supplied log10(relative abundance + 1e-5) coordinates.
# Between the knots the contribution increases linearly from zero to its
# specified maximum. Outside them it is constant on the valid input domain.
# All numbers below are manually chosen priors, not estimated effect sizes.

# Relatively specific CRC-associated organisms and weaker supporting oral taxa.
# The absence floor is -5, so very small detections get only small contributions.
RARE_MARKERS = (
    ("Fusobacterium_nucleatum",          2.60, -5.0, -2.2),
    ("Parvimonas_micra",                2.25, -5.0, -2.5),
    ("Peptostreptococcus_stomatis",      2.25, -5.0, -2.5),
    ("Porphyromonas_asaccharolytica",    1.50, -5.0, -2.7),
    ("Solobacterium_moorei",            1.50, -5.0, -2.5),
    ("Gemella_morbillorum",             1.05, -5.0, -2.8),
    ("Peptostreptococcus_anaerobius",    1.00, -5.0, -2.5),
    ("Porphyromonas_somerae",           0.65, -5.0, -2.7),
    ("Fusobacterium_periodonticum",     0.55, -5.0, -2.5),
    ("Fusobacterium_hwasookii",         0.50, -5.0, -2.5),
    ("Eubacterium_brachy",              0.45, -5.0, -2.7),
    ("Atopobium_parvulum",              0.45, -5.0, -2.5),
    ("Streptococcus_gallolyticus",       0.40, -5.0, -2.5),
    ("Anaerococcus_vaginalis",          0.40, -5.0, -2.7),
    ("Actinomyces_odontolyticus",        0.35, -5.0, -2.5),
    ("Streptococcus_anginosus_group",    0.35, -5.0, -2.5),
    ("Porphyromonas_uenonis",           0.35, -5.0, -2.7),
    ("Dialister_pneumosintes",          0.35, -5.0, -2.5),
    ("Slackia_exigua",                 0.35, -5.0, -2.7),
    ("Fusobacterium_varium",            0.30, -5.0, -2.3),
    ("Fusobacterium_mortiferum",         0.30, -5.0, -2.3),
    ("Porphyromonas_gingivalis",         0.30, -5.0, -2.7),
    ("Porphyromonas_endodontalis",       0.30, -5.0, -2.7),
    ("Eubacterium_nodatum",             0.30, -5.0, -2.7),
    ("Peptoniphilus_asaccharolyticus",   0.25, -5.0, -2.5),
    ("Gemella_haemolysans",             0.20, -5.0, -2.5),
    ("Leptotrichia_buccalis",           0.20, -5.0, -2.5),
)

# For more widespread gut residents, require an abundance above the lower
# knot. Species abundance cannot identify toxin-bearing strains, hence the
# particularly small contribution assigned to B. fragilis.
RESIDENT_MARKERS = (
    ("Clostridium_symbiosum",           1.20, -4.5, -1.8),
    ("Hungatella_hathewayi",            0.90, -4.5, -2.0),
    ("Clostridium_bolteae",             0.40, -4.0, -1.5),
    ("Flavonifractor_plautii",          0.30, -4.0, -1.8),
    ("Bacteroides_fragilis",            0.25, -3.5, -1.5),
    ("Eggerthella_lenta",               0.15, -4.0, -1.8),
)

# A modest counterweight for commonly depleted commensals. These associations
# are less CRC-specific and more diet/cohort dependent than the leading markers.
COMMENSALS = (
    ("Eubacterium_rectale",            -0.35, -4.0, -1.3),
    ("Eubacterium_eligens",            -0.35, -4.0, -1.8),
    ("Faecalibacterium_prausnitzii",    -0.30, -3.5, -1.0),
    ("Roseburia_intestinalis",         -0.25, -4.0, -1.8),
    ("Roseburia_inulinivorans",        -0.20, -4.0, -1.8),
    ("Roseburia_hominis",              -0.15, -4.0, -2.0),
    ("Coprococcus_comes",              -0.15, -4.0, -1.8),
    ("Butyrivibrio_crossotus",         -0.15, -4.5, -2.3),
    ("Anaerostipes_hadrus",            -0.15, -4.0, -1.8),
    ("Ruminococcus_bromii",            -0.12, -4.0, -1.5),
)

# Only affects the reporting threshold, not AUROC. It is not calibrated.
SCORE_OFFSET = -0.75


def build(features, classes):
    """Compile fixed species ramps into the required affine/ReLU network.

    For valid species coordinates z >= -5, the score is
        SCORE_OFFSET + sum(weight * clip((z - low)/(high - low), 0, 1)).
    The control logit is zero and the CRC logit is this score. Matching uses
    the species suffix, including MetaPhlAn3's older species names.
    """
    if len(classes) != 2 or set(classes) != {"control", "CRC"}:
        raise ValueError("Expected the two classes control and CRC")
    crc = list(classes).index("CRC")
    indices = {name.rsplit("|", 1)[-1]: i for i, name in enumerate(features)}
    n_features = len(features)
    W0 = np.zeros((2, n_features), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[crc] = SCORE_OFFSET
    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []

    def hinge(index, knot, output):
        row = np.zeros(n_features, dtype=np.float64)
        row[index] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-knot)
        hidden_outputs.append(output)

    for species, weight, low, high in RARE_MARKERS + RESIDENT_MARKERS + COMMENSALS:
        index = indices.get("s__" + species)
        if index is None:
            continue
        slope = weight / (high - low)
        if low == -5.0:
            # relu(z + 5) equals z + 5 on the entire valid input domain.
            # Moving it to W0 saves one hidden unit per rare marker.
            W0[crc, index] += slope
            b[crc] -= low * slope
        else:
            hinge(index, low, slope)
        hinge(index, high, -slope)

    if not hidden_rows:
        return {"W0": W0, "b": b}
    if len(hidden_rows) > 64:
        raise ValueError("The fixed model exceeds the hidden-unit budget")
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[crc] = hidden_outputs
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
