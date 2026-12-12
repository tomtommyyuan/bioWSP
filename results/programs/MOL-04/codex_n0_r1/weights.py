import numpy as np


def build(features, classes):
    """Construct a hand-set, chemistry-informed predictor of log10 molar solubility.

    The constants are prior estimates, not coefficients fitted to any data.
    The affine backbone is inspired by the usual logP/size/flexibility
    solubility relationships. ReLU terms express a few chemical exceptions.
    """
    if len(classes) != 1:
        raise ValueError("This model has one continuous target: logS.")
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique.")

    def vector(terms):
        result = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            result[idx[name]] = coefficient
        return result

    # Rounded ESOL-like physical prior. Flexibility partly offsets the
    # crystal-packing penalty implicit in size and aromaticity. Halogen mass
    # corrections prevent treating every extra gram as extra molecular size.
    neutral = vector({
        "calc_logp": -0.75,
        "mol_wt": -0.0055,
        "n_rotatable": 0.045,
        "aromatic_proportion": -0.45,
        "n_cl": 0.04,
        "n_br": 0.18,
        "n_i": 0.35,
    })
    intercept = 0.55
    linear = neutral.copy()
    rows, offsets, outputs = [], [], []

    def hinge(terms, bias, coefficient):
        row = vector(terms) if isinstance(terms, dict) else terms.copy()
        rows.append(row)
        offsets.append(float(bias))
        outputs.append(float(coefficient))

    def limited_count(name, coefficient, limit=2.0):
        # coefficient * min(count, limit), for nonnegative group counts.
        linear[idx[name]] += coefficient
        hinge({name: 1.0}, -limit, -coefficient)

    # Modest average ionization offsets: the measurement pH is unknown, so
    # assigning all acids/bases their full pH-7 Henderson-Hasselbalch boost
    # would be unjustified. Multiple sites have diminishing returns.
    limited_count("carboxylic_acid", 0.15)
    limited_count("amine_aliphatic", 0.40)
    limited_count("amine_aromatic", 0.08)
    limited_count("aromatic_n", 0.08)
    limited_count("amidine", 0.65)
    limited_count("sulfonic_acid", 1.00)
    limited_count("quaternary_n", 1.00)

    # An additional hydrophobic-surface penalty, after giving polar sites and
    # aromatic carbon some credit. This repairs a known weak spot of a size
    # and logP formula: hydrocarbons and long, sparsely polar chains.
    hinge({
        "n_c": 1.0,
        "n_hba": -1.0,
        "n_hbd": -1.0,
        "n_aromatic_atoms": -0.25,
    }, -2.0, -0.11)

    # Entirely nonpolar aliphatic compounds have particularly unfavorable
    # hydration. Aromaticity, polar sites, and halogen substitution taper
    # this specific correction; it is bounded by 1.4 log units on structures.
    hinge({
        "n_hba": -1.0,
        "n_hbd": -1.0,
        "aromatic_proportion": -1.0,
        "n_f": -0.35,
        "n_cl": -0.35,
        "n_br": -0.35,
        "n_i": -0.35,
        "quaternary_n": -1.0,
        "sulfonic_acid": -1.0,
    }, 1.0, -1.40)

    # Extra lattice cohesion for extended rigid aromatic systems and for
    # dense networks of hydrogen-bond donors. Flexibility weakens packing.
    hinge({"n_aromatic_rings": 1.0, "n_rotatable": -0.20}, -2.0, -0.18)
    hinge({
        "n_hbd": 1.0,
        "amide": 0.50,
        "sulfonamide": 0.50,
        "aromatic_nh": 0.50,
        "n_rotatable": -0.25,
    }, -2.0, -0.12)
    hinge({"calc_logp": 1.0}, -5.0, -0.12)

    # Small polar liquids are often more soluble than the broad size/logP
    # relationship suggests. Two hinges give zero when there is no donor
    # or acceptor, and otherwise a size-dependent, bounded solvent bonus.
    solvent = vector({"mol_wt": -0.015})
    hinge(solvent, 1.60, 0.80)
    solvent[idx["n_hba"]] -= 1.20
    solvent[idx["n_hbd"]] -= 1.20
    hinge(solvent, 1.60, -0.80)

    # Dissociation in unbuffered water: S_total is approximately
    # S0 + sqrt(K*S0), giving a slope change near logS0 = -pK.
    # These conservative effective pK values are group-level priors.
    # The difference of hinges gates the correction by group presence:
    # strength * min(relu(-neutral_logS - pK), 20 * group_count).
    for group, effective_pk, strength in (
        ("carboxylic_acid", 4.50, 0.40),
        ("amine_aliphatic", 4.00, 0.35),
        ("amidine", 1.50, 0.40),
        ("sulfonic_acid", 0.00, 0.50),
    ):
        onset = -neutral
        hinge(onset, -intercept - effective_pk, strength)
        gated = onset.copy()
        gated[idx[group]] -= 20.0
        hinge(gated, -intercept - effective_pk, -strength)

    # Surviving formal charges are permanent: either sign favors hydration.
    hinge({"net_charge": 1.0}, 0.0, 0.65)
    hinge({"net_charge": -1.0}, 0.0, 0.65)

    # Soften large positive affine predictions. A concentrated solution's
    # molarity decreases with molecular size. This is a soft correction,
    # not an exact bound on the complete model's output.
    upper = linear.copy()
    upper[idx["mol_wt"]] += 0.0006
    hinge(upper, intercept - 1.15, -0.90)

    return {
        "W0": linear[np.newaxis, :],
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.array(offsets, dtype=np.float64),
        "W2": np.array([outputs], dtype=np.float64),
    }
