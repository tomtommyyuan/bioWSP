"""Hand-set biological prior for lethal knockout timing; no fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    early = classes.index("before_e9_5")
    later = classes.index("later_window")
    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    hidden_effects = []

    def hinge(terms, bias, effect):
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_effects.append(effect)

    def measured_clipped(name, mask, effect, limit=2.5):
        # For a binary mask m this is exactly effect * clip(x, -L*m, L*m).
        # Missing measurements contribute zero, even if their imputed x is nonzero.
        hinge({name: 1.0, mask: limit}, 0.0, effect)
        hinge({name: 1.0, mask: -limit}, 0.0, -effect)
        linear[idx[mask]] -= effect * limit

    # Lower Avana scores mean greater dependence of proliferating cells on a gene.
    # This is the dominant prior for failure during rapid early embryonic growth.
    avana = "avana_crispr_mean"
    linear[idx[avana]] = -1.65
    # Preserve monotonicity but reduce discrimination within the extreme tails:
    # slopes are -0.55 below -1.5, -1.65 centrally, and -0.55 above +0.75.
    hinge({avana: -1.0}, -1.5, -1.10)
    hinge({avana: 1.0}, -0.75, 1.10)

    # Redundancy can postpone the consequences of losing one family member.
    # Counts based on short alignments are imperfect, so large counts saturate softly.
    paralogues = "log1p_paralogues_30aa"
    linear[idx[paralogues]] = -0.35
    hinge({paralogues: 1.0}, -1.5, 0.25)

    # Adult abundance provides weak evidence for broadly used cellular machinery.
    # Fibroblasts and ovary receive more weight; cortex-heavy expression supplies
    # a modest counterweight for differentiated tissue functions. Testis is weak
    # evidence because much adult testicular expression is germ-cell-specific.
    panel = "measured_adult_tpm_panel"
    measured_clipped("log1p_tpm_brain_cortex", panel, -0.10)
    measured_clipped("log1p_tpm_transformed_fibroblasts", panel, 0.30)
    measured_clipped("log1p_tpm_ovary", panel, 0.22)
    measured_clipped("log1p_tpm_testis", panel, 0.08)

    # Shorter transcripts weakly favor compact, broadly required cellular genes.
    # Longest-transcript annotation is noisy and is not a direct developmental clock.
    measured_clipped(
        "log1p_transcript_length_max", "measured_transcript_length", -0.22
    )

    # The supplied classes are nearly balanced. This small offset affects the
    # zero threshold only, never the ranking; it is not a calibrated probability.
    intercept = -0.10
    directions = np.zeros(len(classes), dtype=np.float64)
    directions[early] = 0.5
    directions[later] = -0.5
    return {
        "W0": directions[:, None] * linear[None, :],
        "b": directions * intercept,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": directions[:, None]
        * np.asarray(hidden_effects, dtype=np.float64)[None, :],
    }
