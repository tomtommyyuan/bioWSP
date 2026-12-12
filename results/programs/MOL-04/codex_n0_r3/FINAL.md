The final model is in `weights.py`. It predicts log10 aqueous solubility in
mol/L using a linear backbone and a 24-unit ReLU residual layer. Every coefficient
is written by hand; `build()` uses only NumPy and the supplied feature names.
It is deterministic and does not read files, access the network, or start
processes. No training, fitting, optimization, or dataset evaluation was used.

The backbone is the established ESOL relationship:

`logS = 0.16 - 0.63*calc_logp - 0.0062*mol_wt + 0.066*n_rotatable - 0.74*aromatic_proportion`.

LogP describes the preference for water versus an organic environment. Molecular
weight, aromaticity, and flexibility provide rough proxies for the cost of
leaving the condensed phase. The hand-set residual adds:

- A stronger hydrophobic penalty above logP 2 and diminishing hydration benefits
  below logP -1.5.
- Bounded penalties for exposed aliphatic carbon and an additional correction
  for saturated compounds without hydrogen-bonding sites.
- A small-polar-solvent bonus, a cap on flexibility credit, and a modest penalty
  for additional aromatic rings.
- Saturating bonuses for ionizable groups and permanent charge, with a penalty
  for acid/amine pairs that can form strongly bound zwitterionic crystals.

These adjustments address physical effects that neutral-molecule logP and size
alone miss. Ionization bonuses are deliberately modest because measurement pH
is unavailable. Melting point, polymorph, intramolecular hydrogen bonding, and
measurement conditions remain unresolved sources of error. Hidden-test accuracy
cannot be established without scoring feedback.

Validation uses `python3 check.py` for the required interface and
`python3 run.py validate_model.py` for deterministic construction, finite values,
feature-order independence, and qualitative behavior on hand-constructed
descriptor vectors. The synthetic checks contain no target solubilities and do
not fit or select coefficients.

Both validation commands passed. The checker confirmed `W0` shape `(1, 40)`
and a valid 24-unit hidden layer. These results verify implementation only;
there is no measured RMSE or other predictive score available.
