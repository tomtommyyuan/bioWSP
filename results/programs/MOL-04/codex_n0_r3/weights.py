import numpy as np


def build(features, classes):
    """Hand-set solubility model; no data access, estimation, or randomness.

    The linear backbone is the published ESOL relationship. The shallow
    residual uses conservative chemical priors, expressed as affine hinges.
    All constants are fixed in this source, in unscaled descriptor units.
    """
    if len(features) != 40 or len(set(features)) != 40 or len(classes) != 1:
        raise ValueError("Expected 40 distinct descriptors and one target")

    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def skip(name, coefficient):
        linear[idx[name]] += coefficient

    def hinge(coefficients, offset, output):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        hidden.append(row)
        offsets.append(offset)
        outputs.append(output)

    def two_site_bonus(name, first, second):
        # For nonnegative integer counts: 0, first, first + second, ... .
        skip(name, first)
        hinge({name: 1.0}, -1.0, second - first)
        hinge({name: 1.0}, -2.0, -second)

    # ESOL: hydration, size/lattice energy, flexibility, and aromatic packing.
    intercept = 0.16
    skip("calc_logp", -0.63)
    skip("mol_wt", -0.0062)
    skip("n_rotatable", 0.066)
    skip("aromatic_proportion", -0.74)

    # Approach the stronger hydrophobic dependence of the general solubility
    # equation for lipophilic molecules. Very negative logP has diminishing
    # benefit: strong hydration alone does not remove the crystal lattice.
    hinge({"calc_logp": 1.0}, -2.0, -0.18)
    hinge({"calc_logp": -1.0}, -1.5, -0.30)

    # Avoid an unlimited flexibility credit; give large aromatic systems a
    # small additional packing penalty. Neither is a melting-point estimate.
    hinge({"n_rotatable": 1.0}, -12.0, -0.066)
    hinge({"n_aromatic_rings": 1.0}, -2.0, -0.10)

    # A bounded correction for exposed aliphatic carbon, poorly represented
    # by ESOL's shallow logP slope. Polar and ionizable sites reduce it.
    tail = {
        "n_c": 1.0,
        "n_aromatic_atoms": -1.0,
        "n_hba": -2.0,
        "n_hbd": -2.0,
        "n_aliphatic_rings": -1.5,
        "amine_aliphatic": -4.0,
        "carboxylic_acid": -4.0,
        "quaternary_n": -6.0,
        "sulfonic_acid": -6.0,
        "amidine": -4.0,
    }
    hinge(tail, -2.0, -0.18)
    hinge(tail, -10.0, 0.18)  # At most 1.44 log units from this correction.

    # Saturated, nonpolar hydrocarbons lack water-binding sites. Halogens
    # attenuate this specific correction; their effects already enter logP.
    hinge({
        "fraction_csp3": 1.0,
        "n_hba": -1.0,
        "n_hbd": -1.0,
        "n_f": -0.25,
        "n_cl": -0.25,
        "n_br": -0.25,
        "n_i": -0.25,
        "quaternary_n": -1.0,
        "sulfonic_acid": -1.0,
        "amidine": -1.0,
    }, 0.0, -0.65)

    # Small polar solvents often have little lattice penalty. This bonus is
    # min(relu(z), HBA + HBD), so apolar compounds receive none. The size and
    # TPSA terms turn it off for large, highly hydroxylated solids.
    solvent = {
        "mol_wt": -0.01,
        "tpsa": -0.01,
        "calc_logp": -0.25,
        "aromatic_proportion": 0.50,
    }
    hinge(solvent, 1.80, 1.0)
    solvent_gate = dict(solvent)
    solvent_gate.update({"n_hba": -1.0, "n_hbd": -1.0})
    hinge(solvent_gate, 1.80, -1.0)

    # Neutralization hides protonation state. Modest, saturating corrections
    # average over unknown assay pH; they are not fixed-pH pKa predictions.
    two_site_bonus("amine_aliphatic", 0.80, 0.20)
    two_site_bonus("carboxylic_acid", 0.30, 0.10)
    two_site_bonus("sulfonic_acid", 1.35, 0.35)
    two_site_bonus("amidine", 1.10, 0.25)
    skip("amine_aromatic", 0.12)
    hinge({"amine_aromatic": 1.0}, -2.0, -0.12)
    skip("aromatic_n", 0.12)
    hinge({"aromatic_n": 1.0}, -3.0, -0.12)

    # Acid/base coexistence often yields a strongly bound zwitterionic solid.
    # min(acid, amine) = acid - relu(acid - amine), for nonnegative counts.
    skip("carboxylic_acid", -1.10)
    hinge({"carboxylic_acid": 1.0, "amine_aliphatic": -1.0}, 0.0, 1.10)

    # Permanent charge survives standardization. Treat either sign equally,
    # and cap its independent hydration bonus at two elementary charges.
    hinge({"net_charge": 1.0}, 0.0, 1.10)
    hinge({"net_charge": -1.0}, 0.0, 1.10)
    hinge({"net_charge": 1.0}, -2.0, -1.10)
    hinge({"net_charge": -1.0}, -2.0, -1.10)

    return {
        "W0": linear.reshape(1, len(features)),
        "b": np.array([intercept], dtype=np.float64),
        "W1": np.stack(hidden),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": np.asarray(outputs, dtype=np.float64).reshape(1, -1),
    }
