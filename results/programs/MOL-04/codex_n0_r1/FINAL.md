# Hand-written aqueous-solubility model

`weights.py` builds a deterministic NumPy model with an affine backbone and
25 ReLU units. Every coefficient is a hand-set chemical prior; no data,
training, regression, optimization, or score feedback was used.

The neutral backbone predicts log10 solubility in mol/L as

    0.55 - 0.75 calc_logp - 0.0055 mol_wt
         + 0.045 n_rotatable - 0.45 aromatic_proportion
         + 0.04 n_cl + 0.18 n_br + 0.35 n_i

This is an ESOL-inspired relationship, with rounded, manually chosen
coefficients rather than a reproduction of a fitted model. Lipophilicity
penalizes transfer into water. Size and aromaticity approximate the cost of
forming a cavity and escaping a crystal; flexibility partly offsets packing.
Halogen adjustments moderate the size penalty for unusually heavy atoms.

The additional terms account for sparsely polar carbon skeletons, nonpolar
aliphatic compounds, extended aromatic systems, hydrogen-bond networks,
small polar solvents, and very high logP. Ionizable groups receive modest
offsets and a concentration-dependent correction inspired by dissociation
in unbuffered water. Permanent formal charges favor hydration. Group-count
offsets saturate, and a soft upper correction moderates highly positive
affine predictions.

These effects should improve on a constant prediction because they represent
the main competing contributions to aqueous solubility: hydration, molecular
size, crystal cohesion, and ionization. Their magnitudes remain uncertain.
In particular, structure descriptors cannot recover measurement pH,
temperature, polymorph, or actual melting point. There is no measured
accuracy estimate because the data and scoring feedback are unavailable.

Validation passed:

- `python3 check.py`: valid finite arrays, `W0` shape `(1, 40)`, and 25 hidden
  units; sandbox execution succeeded.
- `python3 run.py sanity_check.py`: deterministic construction, finite
  predictions, feature-order independence, expected lipophilicity and
  ionization trends, and zero dissociation correction for absent groups.

Synthetic examples have no target labels and were not used to fit the
coefficients. The checker's random-input outputs are not accuracy estimates.
