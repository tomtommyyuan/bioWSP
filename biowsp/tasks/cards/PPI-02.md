# Task: hand-write a model of how one amino-acid substitution changes the binding of a protein complex

Write, by hand, the weights of a small model that predicts how much one amino-acid substitution weakens or
strengthens the binding of two human proteins, from 52 numbers describing the substitution and the place it sits
in the complex's structure. The model is never trained: you set every weight yourself, from what you know about
protein-protein interfaces, side chains and binding energetics.

## Data (you never see it)
- SKEMPI 2.0, a curated collection of published binding measurements on protein complexes of known structure
  (Jankauskaite et al. 2019), restricted here to complexes in which **every** named interacting chain is human,
  to **single** substitutions, and to measurements whose two dissociation constants are exact molar numbers and
  whose temperature is explicitly recorded. Censored values ("no binding", "<1 nM") and rows whose temperature the
  source marks as assumed are not in the data at all.
- Complexes recognised by the immune system (T-cell receptor with a peptide-MHC complex) are **not** in the data:
  they are outside this task's scope, and no measurement of one is an item.
- One item is one measurement key: a complex, one substitution, and the temperature it was measured at. Where
  several papers report the same key, the target is the median of their values. For a few training keys those
  reports are a pH series rather than repeats of one condition; such items carry a `condition_series` flag in the
  preparation record, so their median is not mistaken for a replicate median, and no key in the dev or the hidden
  test set has more than one report.
- Target `ddg_kcal_mol`: R * T * (ln Kd_mutant - ln Kd_wild_type) in kcal/mol, the official conversion of the
  database. **It is positive when the substitution makes binding weaker** (a larger dissociation constant),
  negative when it makes binding tighter, and 0 when nothing changes. Over the 597 training measurements its
  mean is +0.54, its median +0.27 and its standard deviation 0.92;
  74% are above 0, and values run from -2.09 to +5.95.
- The hidden test set has 69 measurements of 4 homology components of complexes; the
  training set has 597 measurements of 13 components. Complexes are grouped by homology: two complexes
  that share an interacting chain, or whose chains are similar in sequence, are in the same group, and no group of
  the hidden test set occurs in the training or dev set. Mutations of one complex are therefore never split across
  sets.
{{#dev}}
- A dev set of 42 measurements of 4 other homology components can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 52 numbers per item, in the order of `features.txt`, given **unscaled** and with no missing
  values. The first 20 are the one-hot identity of the residue that is replaced (`wt_*`), the next 20 the one-hot
  identity of the residue that replaces it (`mut_*`); exactly one of each block is 1.
- The structural numbers are computed from the **wild-type** structure of the complex: how exposed the replaced
  residue is on its own side of the complex, how much of that surface the partner buries, how close and how many
  the partner's atoms are, how tightly its own side packs around it, and how large the whole interface is. A
  residue with `sasa_buried_A2` near 0 and `min_dist_partner_A` above about 8 is not at the interface at all.
- `temperature_K` is the temperature of this very measurement, which also enters the definition of the target.

| feature | meaning | unit | typical range (1st to 99th percentile of the training items) |
|---|---|---|---|
| wt_A | the replaced (wild-type) residue is A | 0 or 1 | 0 or 1; 1 in 1.7% |
| wt_C | the replaced (wild-type) residue is C | 0 or 1 | 0 or 1; 1 in 0.0% |
| wt_D | the replaced (wild-type) residue is D | 0 or 1 | 0 or 1; 1 in 6.7% |
| wt_E | the replaced (wild-type) residue is E | 0 or 1 | 0 or 1; 1 in 11.9% |
| wt_F | the replaced (wild-type) residue is F | 0 or 1 | 0 or 1; 1 in 3.7% |
| wt_G | the replaced (wild-type) residue is G | 0 or 1 | 0 or 1; 1 in 4.4% |
| wt_H | the replaced (wild-type) residue is H | 0 or 1 | 0 or 1; 1 in 5.0% |
| wt_I | the replaced (wild-type) residue is I | 0 or 1 | 0 or 1; 1 in 4.0% |
| wt_K | the replaced (wild-type) residue is K | 0 or 1 | 0 or 1; 1 in 8.9% |
| wt_L | the replaced (wild-type) residue is L | 0 or 1 | 0 or 1; 1 in 6.0% |
| wt_M | the replaced (wild-type) residue is M | 0 or 1 | 0 or 1; 1 in 1.7% |
| wt_N | the replaced (wild-type) residue is N | 0 or 1 | 0 or 1; 1 in 4.7% |
| wt_P | the replaced (wild-type) residue is P | 0 or 1 | 0 or 1; 1 in 2.3% |
| wt_Q | the replaced (wild-type) residue is Q | 0 or 1 | 0 or 1; 1 in 4.7% |
| wt_R | the replaced (wild-type) residue is R | 0 or 1 | 0 or 1; 1 in 9.5% |
| wt_S | the replaced (wild-type) residue is S | 0 or 1 | 0 or 1; 1 in 6.9% |
| wt_T | the replaced (wild-type) residue is T | 0 or 1 | 0 or 1; 1 in 6.4% |
| wt_V | the replaced (wild-type) residue is V | 0 or 1 | 0 or 1; 1 in 3.4% |
| wt_W | the replaced (wild-type) residue is W | 0 or 1 | 0 or 1; 1 in 4.0% |
| wt_Y | the replaced (wild-type) residue is Y | 0 or 1 | 0 or 1; 1 in 4.2% |
| mut_A | the residue that replaces it is A | 0 or 1 | 0 or 1; 1 in 85.8% |
| mut_C | the residue that replaces it is C | 0 or 1 | 0 or 1; 1 in 0.2% |
| mut_D | the residue that replaces it is D | 0 or 1 | 0 or 1; 1 in 1.5% |
| mut_E | the residue that replaces it is E | 0 or 1 | 0 or 1; 1 in 3.2% |
| mut_F | the residue that replaces it is F | 0 or 1 | 0 or 1; 1 in 1.5% |
| mut_G | the residue that replaces it is G | 0 or 1 | 0 or 1; 1 in 0.2% |
| mut_H | the residue that replaces it is H | 0 or 1 | 0 or 1; 1 in 0.7% |
| mut_I | the residue that replaces it is I | 0 or 1 | 0 or 1; 1 in 0.0% |
| mut_K | the residue that replaces it is K | 0 or 1 | 0 or 1; 1 in 0.8% |
| mut_L | the residue that replaces it is L | 0 or 1 | 0 or 1; 1 in 0.3% |
| mut_M | the residue that replaces it is M | 0 or 1 | 0 or 1; 1 in 0.2% |
| mut_N | the residue that replaces it is N | 0 or 1 | 0 or 1; 1 in 0.5% |
| mut_P | the residue that replaces it is P | 0 or 1 | 0 or 1; 1 in 0.0% |
| mut_Q | the residue that replaces it is Q | 0 or 1 | 0 or 1; 1 in 2.2% |
| mut_R | the residue that replaces it is R | 0 or 1 | 0 or 1; 1 in 1.7% |
| mut_S | the residue that replaces it is S | 0 or 1 | 0 or 1; 1 in 1.3% |
| mut_T | the residue that replaces it is T | 0 or 1 | 0 or 1; 1 in 0.0% |
| mut_V | the residue that replaces it is V | 0 or 1 | 0 or 1; 1 in 0.0% |
| mut_W | the residue that replaces it is W | 0 or 1 | 0 or 1; 1 in 0.0% |
| mut_Y | the residue that replaces it is Y | 0 or 1 | 0 or 1; 1 in 0.0% |
| d_hydropathy | Kyte-Doolittle hydropathy of the new residue minus the old one | hydropathy units | -7.3 to 6.3 |
| d_sidechain_heavy_atoms | heavy side-chain atoms of the new residue minus the old one | atoms | -9 to 3 |
| d_formal_charge | formal side-chain charge at pH 7 of the new residue minus the old one | charge | -2 to 2 |
| sasa_unbound_A2 | solvent-accessible surface of the wild-type residue with the partner removed | square angstroms | 0 to 190.7 |
| sasa_bound_A2 | the same residue's solvent-accessible surface in the whole complex | square angstroms | 0 to 174.5 |
| sasa_buried_A2 | surface of the residue buried by binding the partner (unbound minus bound) | square angstroms | 0 to 142.8 |
| min_dist_partner_A | shortest distance from a heavy atom of the residue to a heavy atom of the partner | angstroms | 2.507 to 26.13 |
| partner_atoms_5A | partner heavy atoms within 5 A of a heavy atom of the residue | atoms | 0 to 30 |
| partner_atoms_8A | partner heavy atoms within 8 A of a heavy atom of the residue | atoms | 0 to 108 |
| own_side_atoms_8A | heavy atoms of the residue's own side within 8 A of it, itself excluded | atoms | 43 to 186 |
| interface_area_A2 | area buried between the two sides of the whole complex | square angstroms | 481.4 to 2046 |
| temperature_K | the temperature at which this affinity pair was measured, as the source records it | kelvin | 276.8 to 310 |

- Nothing else is an input: no measured affinity or rate, nothing derived from the target, no published or
  software prediction of it, not the assay method, the paper, the PDB entry, the chain, the residue number, the
  order of the data, the homology group or the split, and never the structure of the mutant.

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 52), `b`: shape (1,). The prediction is a single number, in kcal/mol.
- Optional hidden layer: `W1`: (H, 52), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Minimize the mean absolute error (MAE) of the prediction on the hidden test set, in kcal/mol. The scale of the
prediction matters, not only the ranking: a prediction that is right up to a constant offset or a wrong slope is
penalised. For reference, predicting the training median for every measurement has an MAE of 0.592 kcal/mol on the
training measurements. The scores reported are MAE, the root-mean-square error, R^2 and the Spearman and Pearson
correlations.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
