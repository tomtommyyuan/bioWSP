# Final hand-written binding model

`weights.py` contains the final, self-contained `build(features, classes)`.
It returns float64 NumPy arrays with shapes W0=(1,52), b=(1,), W1=(16,52),
b1=(16,), and W2=(1,16). Positive predictions mean weaker binding, in kcal/mol.
Every coefficient was specified manually. No training, regression, optimization,
measurement-level data access, network access, or external prediction was used.
`build` performs only deterministic array construction and named feature lookup.

## What the model does

The structural contact budget is

```
s = 0.014 * sasa_buried_A2
  + 0.012 * partner_atoms_5A
  + 0.001 * partner_atoms_8A
```

The burial coefficient represents an effective 14 cal/mol per square angstrom;
nearby partner atoms provide a smaller correction for contact density. The
8-angstrom neighborhood receives much less weight than direct contacts.

A hand-written residue potential represents how much native contact energy a
side chain might contribute:

| Residue(s) | Potential (kcal/mol) |
|---|---:|
| G | 0.00 |
| A | 0.10 |
| S, T | 0.60 |
| C, P | 0.80 |
| D, E, N, Q, V | 1.20 |
| H, K | 1.40 |
| I, L, M | 1.50 |
| F | 2.00 |
| R | 2.20 |
| Y | 2.50 |
| W | 3.00 |

These are heuristic capacities, not measured or fitted residue energies.
Aromatic residues and arginine can form binding hotspots, while smaller polar
and aliphatic residues usually contribute less.

Define `C(a,s) = relu(a) - relu(a-s)`. Since the structural budget is
nonnegative, this equals `min(max(a,0),s)` and requires just two hidden units.
Let `L = potential(wt) - potential(mut)`. The main contribution is

```
C(L,s) - 0.30 * C(-L,s)
```

Thus a loss is limited both by the chemical change and by the amount of partner
contact. A possible gain receives only 30% of the corresponding magnitude:
the wild-type structure cannot establish favorable geometry for a new side
chain. This asymmetry also reflects the predominance of weakening mutations.

Additional terms are:

- `0.18 * (C(d_formal_charge,s) + C(-d_formal_charge,s))` for charge disruption.
  Reversals can receive a larger penalty than neutralizations.
- `0.10 * C(d_sidechain_heavy_atoms,s)` for possible clashes on side-chain growth.
- `0.20 * C(mut_G-wt_G,s)` for glycine's extra backbone flexibility.
- `0.70 * C(mut_P-wt_P,s)` for proline's backbone constraint and loss of an
  amide hydrogen.
- A small short-contact penalty when a mutation leaves a chemical group:
  `0.35 * relu(3.5-min_dist_partner_A)` for leaving DEKR, and
  `0.18 * relu(3.5-min_dist_partner_A)` for leaving HNQSTWY. Each penalty applies
  only when the wild type belongs to that group and the mutant does not.
  One-hot selectors implement these conditions in one hidden layer. Such close
  contacts are compatible with hydrogen bonds; the model does not assert that
  a particular bond exists.

The intercept is **0.27 kcal/mol**, the training median supplied in TASK.md.
Remote residues with no partner contacts return this small positive prior.
The linear skip weights are zero. Twelve units implement the first six capped
terms, two implement the proline term, and two implement short-contact terms.

The final model omits own-side packing and fractional-burial corrections because
their trials worsened dev MAE. It also does not assign effects to total interface
area or temperature: the available inputs do not establish a transferable
global size correction or an enthalpy/entropy-based temperature dependence.

## Development evaluations

Nine of the ten permitted evaluations were used. All candidate coefficients
were chosen by hand; only aggregate dev metrics were observed. The retained
model had the lowest observed MAE.

| Call | Candidate | MAE | RMSE | R² | Spearman | Pearson |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Residue potential × capped engagement; prior 0.06 | 0.802 | 1.202 | -0.0619 | 0.3075 | 0.3365 |
| 2 | Constant supplied training median, 0.27 | 0.879 | 1.285 | -0.2135 | 0.0000 | 0.0000 |
| 3 | Stronger engagement; prior 0.10 | 0.775 | 1.178 | -0.0207 | 0.2863 | 0.3305 |
| 4 | Accidental repeat of call 3 | 0.775 | 1.178 | -0.0207 | 0.2863 | 0.3305 |
| 5 | Chemical change capped by contact budget | 0.769 | 1.156 | 0.0169 | 0.3211 | 0.3416 |
| 6 | Call 5 plus fractional-burial core term | 0.776 | 1.148 | 0.0318 | 0.3362 | 0.3717 |
| 7 | Call 5 plus short-contact chemistry terms | 0.764 | 1.148 | 0.0303 | 0.3090 | 0.3510 |
| 8 | Call 7 plus proline and own-side packing terms | 0.770 | 1.148 | 0.0302 | 0.2935 | 0.3390 |
| 9 | **Final: call 8 without packing, prior 0.27** | **0.760** | **1.116** | **0.0842** | **0.3090** | **0.3510** |

Call 4 repeated call 3 because a proposed file replacement made inside the
`run.py` sandbox did not persist into the workspace. Subsequent replacements
used direct file edits. The duplicate is included in the evaluation count.
After call 9, only comments and the module docstring changed in `weights.py`;
the numerical model is unchanged.

The final dev MAE is 0.119 kcal/mol lower than the constant baseline, about a
14% reduction. These 42 measurements cover only four homology components, and
the improvements between several candidates are small. Dev model selection
does not establish performance on the unseen homology components. The model
cannot resolve partner chemistry, mutant conformations, water networks, pH,
or long-range conformational effects from these inputs.

## Validation

- `python3 check.py` passed for the final 16-unit model, confirming valid shapes,
  finite weights, sandbox-compatible construction, and synthetic evaluation.
- `python3 run.py review_model.py` passed deterministic-build and feature-order
  checks, all 400 remote identity/substitution pairs, identity controls, and
  qualitative checks for increasing burial, aromatic losses, possible gains,
  and proline introduction. Its examples are invented and never used for fitting.

The final files are `weights.py`, this report, and `review_model.py`, the
reproducible synthetic check script. No hidden-test evaluation was performed.
