The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified residual ReLU architecture, using 38 hidden
units. Every constant was selected by hand from qualitative interface energetics;
there is no training, optimization, regression, or measurement access.

Positive predictions mean weaker binding, in kcal/mol. Five chemical terms model
nonpolar surface, aromatic packing, positive and negative ionic contacts, and
neutral hydrogen bonds. Each term compares fixed wild-type and mutant side-chain
potentials. Its magnitude is limited by the residue's buried surface and close
partner contacts. In particular, for nonnegative structural support s, two hidden
units compute `relu(d) - relu(d - s) = min(max(d, 0), s)`. Applying this separately
to losses and gains allows strong loss of existing interactions and more cautious
credit for new interactions whose geometry is unknown. Alanine retains a methyl
group, so the calculation does not treat an alanine substitution as deletion of
the entire residue.

Small additional terms represent cavities, steric enlargement, charge reversal,
and backbone changes involving proline or glycine. An extra burial-dependent term
recognizes potential hotspots, especially tryptophan, tyrosine, and arginine, when
the partner buries much of the site's unbound accessible surface. This is a prior
on energetics, not an identification of experimentally measured hotspots.

The model has no global positive offset. It gives zero for identity substitutions
and for ordinary substitutions with zero partner burial and zero close contacts.
Proline and glycine can have small effects away from the interface through their
backbone contribution, modulated by own-side packing. This local dependence should
transfer better across unrelated complexes than a uniform mutation penalty.
Conservative substitutions largely cancel their shared chemical contributions.

The model deliberately does not infer salt-bridge partners, hydrogen-bond
orientation, disulfides, secondary structure, or mutant relaxation from features
that cannot reveal them. It uses residue identities instead of the redundant
hydropathy delta. Global interface area does not rescale a local free-energy
change. Temperature is not used: the narrow stated temperature range and missing
enthalpy/entropy information do not justify a particular temperature dependence.
These omissions and the capped contributions make the estimates conservative;
large rearrangements and extreme hotspots may be underestimated.

Both authorized validation commands passed:

- `python3 check.py`: valid shapes and finite weights, with 38 hidden units.
- `python3 run.py verify_model.py`: determinism, feature-name ordering, finite
  outputs across 1,600 synthetic cases, identity neutrality, remote-site
  neutrality, and increasing loss with increasing burial for W-to-A.

Synthetic examples are behavior checks, not measured accuracy. No MAE or other
predictive performance can be established without the hidden evaluation.
