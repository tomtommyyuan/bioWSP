# Hand-written aqueous-solubility model

`weights.py` implements `build(features, classes)` using NumPy and returns
an affine predictor with 28 ReLU units. Every coefficient is a fixed,
hand-selected constant. There is no training, fitting, data access, or
randomness in the builder.

The main term is

    0.45 - 0.90*calc_logp - 0.0035*mol_wt
         - 0.25*aromatic_proportion + 0.04*n_rotatable

with smaller terms for hydrogen-bonding groups and saturated rings.
Lipophilicity approximates the cost of hydration, while size, aromatic
surfaces, hydrogen bonding, and rigidity approximate crystal cohesion.
The ReLU layer adds the following chemical corrections:

- Extended aromatic systems receive extra packing penalties, moderated
  by flexibility. Nitrogen-rich aromatic systems receive a further
  modest lattice penalty.
- Exposed alkyl segments reduce solubility. The correction is limited
  by rotatable bonds so large saturated ring systems do not receive
  the full penalty of a long open chain.
- A small-molecule hydration bonus requires an acceptor and fades with
  molecular weight and crystal-forming functional groups.
- The lipophilicity slope becomes weaker below logP zero, accounting
  for the fact that very polar solids can still have strong lattices.
  Above logP five, it approaches a slope of minus one.
- Acids, bases, and permanent charges receive bounded solubility
  increases. Acid/base pairs receive a zwitterionic lattice correction.
  Ionization effects are deliberately modest because measurement pH
  and experimental salt form are unavailable.

These terms should capture broad hydration and solid-state trends while
preserving the absolute log10(mol/L) scale. Melting point, polymorph,
measurement pH, and detailed atom connectivity remain unavailable;
the corresponding corrections are approximate. No predictive accuracy
or hidden-test RMSE is claimed.

Both validation commands passed: `python3 check.py` verified the sandbox
and array requirements, and `python3 run.py sanity_check.py` checked
constructed descriptor examples, deterministic construction,
feature-order independence, and the algebra of the bounded corrections.
The checker confirmed `W0` shape `(1, 40)` and 28 hidden units.
Synthetic examples contain no measured target values and are not used
to fit coefficients. Their qualitative predictions include 1.009 for
a small alcohol, -3.095 for a long-chain alcohol, and -6.547 for a
four-ring aromatic system, all in log10(mol/L).
