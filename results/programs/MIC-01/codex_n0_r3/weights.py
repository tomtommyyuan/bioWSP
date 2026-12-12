import numpy as np


# (species, maximum score contribution, lower log abundance, upper log abundance).
# These are subjective, hand-written evidence weights, not fitted effect sizes.
# Each contribution is weight * clip((x - lower) / (upper - lower), 0, 1).
_BOUNDED = (
    # Repeatedly reported CRC-associated oral anaerobes: the principal evidence.
    ("Fusobacterium_nucleatum",          2.60, -5.0, -2.7),
    ("Parvimonas_micra",                2.30, -5.0, -2.7),
    ("Peptostreptococcus_stomatis",      2.20, -5.0, -2.7),
    ("Porphyromonas_asaccharolytica",    1.70, -5.0, -2.7),
    ("Gemella_morbillorum",             1.60, -5.0, -2.7),
    ("Solobacterium_moorei",            1.60, -5.0, -2.7),
    # Enteric markers: use abundance above a low floor, rather than mere presence.
    ("Clostridium_symbiosum",           1.30, -4.3, -1.7),
    ("Hungatella_hathewayi",            1.10, -4.6, -2.0),
    ("Clostridium_bolteae",             0.60, -4.0, -1.5),
    ("Clostridium_citroniae",           0.40, -4.3, -2.0),
    ("Clostridium_asparagiforme",       0.35, -4.3, -2.0),
    # Additional species-level evidence, discounted for weaker consistency.
    ("Peptostreptococcus_anaerobius",    0.90, -5.0, -2.5),
    ("Fusobacterium_periodonticum",     0.75, -5.0, -2.7),
    ("Porphyromonas_uenonis",           0.60, -5.0, -2.7),
    ("Campylobacter_rectus",            0.60, -5.0, -3.0),
    ("Prevotella_intermedia",           0.55, -5.0, -2.7),
    ("Porphyromonas_gingivalis",        0.50, -5.0, -2.7),
    ("Dialister_pneumosintes",          0.50, -5.0, -2.7),
    ("Campylobacter_showae",            0.45, -5.0, -3.0),
    ("Atopobium_parvulum",              0.45, -5.0, -2.5),
    ("Streptococcus_anginosus_group",   0.45, -5.0, -2.5),
    ("Streptococcus_gallolyticus",      0.35, -5.0, -2.5),
    ("Actinomyces_odontolyticus",        0.30, -5.0, -2.5),
    # Species abundance cannot identify enterotoxigenic strains: a small weight.
    ("Bacteroides_fragilis",            0.30, -3.5, -1.0),
    # Modest counter-evidence from common saccharolytic/butyrate-associated taxa.
    # Depletion is nonspecific, especially with nonhealthy study controls.
    ("Faecalibacterium_prausnitzii",    -0.55, -3.0, -1.0),
    ("Eubacterium_rectale",            -0.55, -3.5, -1.5),
    ("Roseburia_intestinalis",         -0.40, -4.0, -2.0),
    ("Eubacterium_eligens",            -0.35, -4.0, -2.0),
    ("Roseburia_inulinivorans",        -0.25, -4.0, -2.0),
    ("Roseburia_hominis",              -0.20, -4.0, -2.0),
    ("Coprococcus_comes",             -0.20, -4.0, -2.0),
    ("Butyrivibrio_crossotus",         -0.20, -4.5, -2.5),
)

# Small supplementary contributions, in score units per log10 abundance step
# above nondetection. On the valid species domain [-5, approximately 0], these
# have a naturally limited range and do not need additional hidden neurons.
_LINEAR = (
    ("Eubacterium_brachy",             0.080),
    ("Eubacterium_nodatum",            0.060),
    ("Slackia_exigua",                0.060),
    ("Porphyromonas_endodontalis",     0.080),
    ("Parvimonas_sp_oral_taxon_110",    0.060),
    ("Selenomonas_sputigena",          0.050),
    ("Fusicatenibacter_saccharivorans", -0.060),
    ("Coprococcus_catus",             -0.035),
    ("Coprococcus_eutactus",          -0.035),
)


def build(features, classes):
    """Compile fixed biological priors into the specified two-logit ReLU model.

    Pure and deterministic: only feature/class names and the constants above
    are used. No data access, fitting, randomness, or external resources.
    """
    if len(classes) != 2 or set(classes) != {"control", "CRC"}:
        raise ValueError("Expected the two classes control and CRC")

    n_features = len(features)
    idx = {feature.split("|")[-1]: i for i, feature in enumerate(features)}
    linear = np.zeros(n_features, dtype=np.float64)
    intercept = -0.35  # Uncalibrated decision threshold; no effect on AUROC.

    for species, coefficient in _LINEAR:
        j = idx.get("s__" + species)
        if j is not None:
            linear[j] += coefficient
            intercept += 5.0 * coefficient  # coefficient * (x + 5).

    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []
    for species, weight, lower, upper in _BOUNDED:
        j = idx.get("s__" + species)
        if j is None:
            continue
        # relu(x - lower) - relu(x - upper) is a capped abundance ramp.
        row = np.zeros(n_features, dtype=np.float64)
        row[j] = 1.0
        slope = weight / (upper - lower)
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((-lower, -upper))
        hidden_outputs.extend((slope, -slope))

    sign = np.array([0.5 if c == "CRC" else -0.5 for c in classes])
    result = {
        "W0": np.outer(sign, linear),
        "b": sign * intercept,
    }
    if hidden_rows:
        result.update({
            "W1": np.stack(hidden_rows),
            "b1": np.array(hidden_biases, dtype=np.float64),
            "W2": np.outer(sign, np.array(hidden_outputs, dtype=np.float64)),
        })
    return result
