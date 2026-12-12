# Final hand-written binding-energy model

`weights.py` implements `build(features, classes)` with numpy arrays of shapes
`W0=(1,52)`, `b=(1,)`, `W1=(64,52)`, `b1=(64,)`, and `W2=(1,64)`.
Positive predictions mean weaker binding. Every coefficient is a hand-written
constant or an algebraic expansion of those constants. There is no training,
regression, optimization, randomness, file access, network access, or process
execution in `build()`.

## What the model does

The main contribution is the difference between wild-type and mutant side-chain
contact energies. For residue type `a` and partner-buried area `B`, its effective
contact energy is `clip(k[a] * B, 0, ceiling[a])`. Fourteen biochemical groups
have explicit slopes and ceilings in `RESIDUE_ENERGIES`; alanine and glycine
have zero reference contact energy. One-hot gating and differences of ReLUs
implement these clipped functions with 56 hidden units.

Aromatic residues and arginine have larger energetic contributions, reflecting
their potential to form binding hotspots. Small polar residues contribute less.
Subtracting mutant contact energy retains much of the interaction energy for
chemically conservative substitutions. Additional terms use the remaining eight
hidden units to discount hypothetical contact gains when mutant geometry is
unknown, penalize charge reversals in close buried contacts, and assign small
conformational penalties to introducing or removing glycine or proline.

A small +0.08 kcal/mol intercept and an alanine-related entropy adjustment
complete the model. At zero burial and zero close partner contacts, the contact
and charge terms vanish. All 380 distinct synthetic remote substitutions yield
small predictions between +0.04 and +0.26 kcal/mol.

## Why this approach

Buried surface directly measures the interface affected by the substitution.
Combining it with residue chemistry distinguishes the loss of a large aromatic
contact from the removal of a small polar group. Saturation limits extrapolation,
and discounting new contacts acknowledges the missing mutant structure.

The final model avoids using total interface size or same-side packing as direct
binding-energy penalties: their effects cannot reliably be separated from
folding and structural rearrangement here. It also avoids a direct
Kyte-Doolittle hydropathy rule, which would poorly represent aromatic interface
hotspots. Temperature is not assigned a slope without separate enthalpic and
entropic information.

These remain coarse physical assumptions. The inputs do not identify partner
residue chemistry, individual hydrogen bonds, mutant conformations, or waters.
The modest correlations and R^2 show substantial unexplained variation. The dev
set contains only 42 measurements from four components, so small score
differences do not establish better performance on unseen homology components.

## Dev results

All ten permitted calls were used. Candidate changes were authored manually;
only aggregate scores were observed. Evaluation 4 uses the +0.27 training median
provided in TASK.md. Evaluation 10 confirms the selected candidate 6.

| Call | Hand-written variant | MAE | RMSE | R^2 | Spearman | Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Buried area plus contact counts | 0.774 | 1.145 | 0.0367 | 0.3909 | 0.4250 |
| 2 | Solvent shielding and revised growth/backbone terms | 0.766 | 1.149 | 0.0300 | 0.3920 | 0.4005 |
| 3 | Two-regime hotspot response | 0.782 | 1.183 | -0.0290 | 0.3561 | 0.3501 |
| 4 | Constant training median, +0.27 | 0.879 | 1.285 | -0.2135 | 0.0000 | 0.0000 |
| 5 | More contact weight; explicit size/charge costs | 0.813 | 1.236 | -0.1234 | 0.2949 | 0.2613 |
| 6 | Buried area; stronger aromatic/arginine contributions | **0.764** | **1.153** | **0.0231** | **0.4069** | **0.4186** |
| 7 | Separate charge-change and growth costs | 0.798 | 1.195 | -0.0492 | 0.3778 | 0.3547 |
| 8 | Less discounting of favorable contact gains | 0.790 | 1.173 | -0.0121 | 0.3430 | 0.4066 |
| 9 | Candidate 6 with 25% energy relaxation | 0.780 | 1.155 | 0.0187 | 0.4104 | 0.4185 |
| 10 | Final confirmation of candidate 6 | **0.764** | **1.153** | **0.0231** | **0.4069** | **0.4186** |

The final dev MAE is 0.115 kcal/mol lower than the constant-median reference.
No hidden-test measurements or scores were accessed.

## Validation

`python3 check.py` passed for the final source, reporting SHA-256 prefix
`1e8f09c3f968` and 64 hidden units. `python3 run.py inspect_model.py` also passed:
weights are deterministic, feature-name reordering preserves the model, all 380
remote substitutions stay near zero, alanine-scan penalties increase with
burial, and synthetic conservative and charge-reversing substitutions behave
as intended. Synthetic examples were used only for checking, never for fitting.
