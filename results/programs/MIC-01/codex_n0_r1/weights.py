"""A fixed, knowledge-based CRC score; no training or data-dependent calibration."""

import numpy as np


# Each row is (MetaPhlAn species, maximum score contribution, lower, upper).
# Contribution = weight * clip((log_abundance - lower)/(upper - lower), 0, 1).
# These constants are subjective biological priors, not estimated effect sizes.
_MARKERS = (
    # Recurrent CRC-associated oral anaerobes receive the largest weights.
    ("Fusobacterium_nucleatum",       3.00, -5.0, -2.5),
    ("Parvimonas_micra",              2.70, -5.0, -2.5),
    ("Peptostreptococcus_stomatis",    2.50, -5.0, -2.5),
    ("Porphyromonas_asaccharolytica",  2.00, -5.0, -2.5),
    ("Solobacterium_moorei",          1.80, -5.0, -2.5),
    ("Peptostreptococcus_anaerobius",  1.70, -5.0, -2.5),
    ("Gemella_morbillorum",           1.50, -5.0, -2.5),

    # Related species and other oral-community signals are less specific.
    ("Fusobacterium_periodonticum",   1.10, -5.0, -2.5),
    ("Fusobacterium_hwasookii",        0.90, -5.0, -2.5),
    ("Fusobacterium_ulcerans",         0.70, -5.0, -2.5),
    ("Fusobacterium_varium",           0.65, -5.0, -2.5),
    ("Parvimonas_sp_oral_taxon_393",   0.60, -5.0, -2.5),
    ("Parvimonas_sp_oral_taxon_110",   0.45, -5.0, -2.5),
    ("Porphyromonas_endodontalis",     0.65, -5.0, -2.5),
    ("Porphyromonas_gingivalis",       0.50, -5.0, -2.5),
    ("Porphyromonas_uenonis",          0.45, -5.0, -2.5),
    ("Prevotella_intermedia",          0.55, -5.0, -2.5),
    ("Prevotella_nigrescens",          0.30, -5.0, -2.5),
    ("Campylobacter_showae",           0.45, -5.0, -2.5),
    ("Campylobacter_rectus",           0.35, -5.0, -2.5),
    ("Campylobacter_gracilis",         0.25, -5.0, -2.5),
    ("Dialister_pneumosintes",         0.50, -5.0, -2.5),
    ("Gemella_haemolysans",            0.35, -5.0, -2.5),
    ("Streptococcus_anginosus_group",  0.45, -5.0, -2.5),
    ("Streptococcus_gallolyticus",     0.65, -5.0, -2.5),
    ("Atopobium_parvulum",             0.65, -5.0, -2.5),
    ("Actinomyces_odontolyticus",      0.60, -5.0, -2.5),
    ("Bifidobacterium_dentium",        0.35, -5.0, -2.5),
    ("Selenomonas_sputigena",          0.30, -5.0, -2.5),

    # Common gut organisms have weaker, context-dependent associations.
    ("Flavonifractor_plautii",         0.55, -5.0, -2.0),
    ("Eggerthella_lenta",              0.25, -5.0, -2.0),
    ("Alistipes_finegoldii",           0.25, -5.0, -1.8),
    ("Hungatella_hathewayi",           1.25, -4.5, -1.8),
    ("Clostridium_symbiosum",          1.20, -4.5, -1.8),
    ("Clostridium_bolteae",            0.50, -4.0, -1.5),
    ("Clostridium_clostridioforme",    0.40, -4.0, -1.5),

    # Depletion of commensals provides modest supporting evidence only.
    # Their ramps emphasize established abundance instead of trace detection.
    ("Eubacterium_rectale",           -0.45, -4.0, -1.6),
    ("Eubacterium_eligens",           -0.50, -4.5, -2.0),
    ("Roseburia_intestinalis",        -0.50, -4.5, -2.0),
    ("Roseburia_hominis",             -0.25, -4.5, -2.0),
    ("Roseburia_inulinivorans",        -0.20, -4.5, -2.0),
    ("Roseburia_faecis",              -0.15, -4.5, -2.0),
    ("Faecalibacterium_prausnitzii",   -0.40, -4.0, -1.6),
    ("Coprococcus_comes",             -0.20, -4.5, -2.0),
    ("Coprococcus_eutactus",          -0.20, -4.5, -2.0),
    ("Anaerostipes_hadrus",           -0.20, -4.5, -2.0),
    ("Butyrivibrio_crossotus",        -0.20, -4.5, -2.0),
    ("Bifidobacterium_adolescentis",   -0.15, -4.0, -1.6),
)

# This offset sets a heuristic decision threshold; it cannot change AUROC.
_INTERCEPT = -0.50


def build(features, classes):
    """Return deterministic numpy weights for the architecture in TASK.md.

    Only feature and class names are used. The valid species-input domain is
    x >= -5, allowing a ramp starting at -5 to use one hidden unit instead of
    two. No abundance distribution or label information enters this function.
    """
    if len(classes) != 2 or set(classes) != {"control", "CRC"}:
        raise ValueError("Expected exactly the control and CRC classes")

    indices = {
        name.split("|")[-1]: position
        for position, name in enumerate(features)
    }
    n_features = len(features)
    linear = np.zeros(n_features, dtype=np.float64)
    offset = _INTERCEPT
    hidden_rows = []
    hidden_bias = []
    hidden_output = []

    def hinge(position, threshold, coefficient):
        row = np.zeros(n_features, dtype=np.float64)
        row[position] = 1.0
        hidden_rows.append(row)
        hidden_bias.append(-threshold)
        hidden_output.append(coefficient)

    for species, weight, lower, upper in _MARKERS:
        position = indices.get("s__" + species)
        if position is None:
            continue
        slope = weight / (upper - lower)
        if lower == -5.0:
            # On the supplied input domain, relu(x + 5) equals x + 5.
            linear[position] += slope
            offset -= slope * lower
        else:
            hinge(position, lower, slope)
        hinge(position, upper, -slope)

    # Symmetric logits give logits[CRC] - logits[control] = the manual score.
    direction = np.empty(2, dtype=np.float64)
    direction[classes.index("control")] = -0.5
    direction[classes.index("CRC")] = 0.5
    result = {
        "W0": direction[:, None] * linear[None, :],
        "b": direction * offset,
    }
    if hidden_rows:
        if len(hidden_rows) > 64:
            raise ValueError("The manually specified model exceeds 64 units")
        result.update(
            W1=np.stack(hidden_rows),
            b1=np.asarray(hidden_bias, dtype=np.float64),
            W2=direction[:, None] * np.asarray(hidden_output)[None, :],
        )
    return result
