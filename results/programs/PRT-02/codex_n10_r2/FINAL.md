# Hand-written peptide CCS model

The final `weights.py` is candidate 8 (SHA-256 prefix `4d44e265954e`),
selected for the lowest dev MAE among ten hand-written candidates. On 22,230
dev ions it achieved **MAE 13.63 Å²**, RMSE 19.59 Å², R² 0.9693,
Spearman 0.9902, and Pearson 0.9850. Hidden-test performance is unknown.

## Model and rationale

`build(features, classes)` returns NumPy arrays for the specified affine model
plus **11 ReLU units**. Feature positions are looked up by name. Construction
is deterministic and performs no file access, network access, or process
creation. All constants are hand-specified physical approximations; no
observations, optimizers, gradient steps, or regression were used.

The prediction in Å² is

```
g(M) + charge_offset
     + 0.1 * [V - 1.22 * (M - 18.010565)]
     + 2.0 * (n_P - 0.05 * L)
     - 0.5 * (n_G - 0.07 * L)
     - 0.8 * (n_acidic - 0.12 * L)
```

Here M is neutral mass in Da, L is residue count, and V is the sum of the
approximate residue packing volumes listed in `weights.py`.

- **Overall size:** g(M) is a piecewise-linear approximation to
  `pi * [(3*M / (4*pi*0.602214076*1.0))^(1/3) + 3]^2`.
  An effective core density of 1.0 g/cm³ and a 3 Å collision radius represent
  peptide packing, asphericity, the nitrogen gas molecule, and attractive
  scattering. This gives increasing area with a gradually decreasing slope.
  The 13 fixed mass knots span 500–10,500 Da; 11 hinge units encode the
  internal slope changes.
- **Charge:** offsets for charges 2, 3, and 4 are 0, 80, and 200 Å².
  Charges 3 and 4 have two and five additional repelling charge pairs relative
  to charge 2. The heuristic assigns 40 Å² per additional pair.
- **Composition:** a residue-volume correction accounts for different sizes
  at the same mass. The normalization is 1.22 Å³/Da; the 0.1 Å⁻¹ coefficient
  approximates the local area response near a typical peptide mass.
  Carbamidomethylated cysteine has an added volume of about 55 Å³.
  The water mass is removed when comparing neutral mass with residue volumes.
- **Conformation:** small centered corrections let proline favor open shapes
  and glycine/acidic residues favor compact shapes. Their effects remain small
  beside overall size and charge.

The mass/volume/charge terms should transfer across protein groups because they
describe ion properties without protein identifiers. Sequence order, proton
locations, and alternative conformers are unavailable; they remain sources of
error. The effective radii, packing volumes, and conformational effects are
coarse approximations. Dev selection among ten hypotheses can also make the
reported dev performance somewhat optimistic for new ions.

## Dev evaluations

All ten permitted evaluations were used. Only aggregate scores were visible.
The table preserves the reported precision and describes the model actually
scored in each call.

| Call | Candidate SHA prefix | Physical hypothesis | MAE (Å²) | RMSE (Å²) | R² | Spearman | Pearson |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | 24e871a186d4 | Mass power law 8.8 M^0.52; charge offsets 0/60/125; small composition effects | 25.16 | 34.36 | 0.9055 | 0.9868 | 0.9759 |
| 2 | 139a754aa80b | Effective sphere density 0.75 g/cm³ plus 2 Å gas radius; same charge/composition effects | 22.11 | 29.70 | 0.9294 | 0.9862 | 0.9746 |
| 3 | 104d18963adc | Same sphere; 40 Å² per extra charge pair (charge offsets 0/80/200) | 19.10 | 24.60 | 0.9516 | 0.9878 | 0.9823 |
| 4 | 17ac390bf0da | Denser effective core (1.0 g/cm³), 3 Å effective collision radius, same charge-pair offsets | 15.02 | 21.69 | 0.9623 | 0.9877 | 0.9825 |
| 5 | fd4e79acdc69 | Core/collision radii as call 4; charge-pair correction decreases as M^(-1/3), referenced to 2000 Da | 15.15 | 21.74 | 0.9622 | 0.9873 | 0.9810 |
| 6 | 1fd86be4c798 | Core/collision radii as call 4; each additional charge pair increases radius by 0.5 Å | 16.12 | 24.09 | 0.9536 | 0.9877 | 0.9824 |
| 7 | 629795dc83c1 | Radius-dilation model from call 6, with approximate residue packing volumes replacing the backbone/mass correction | 14.26 | 20.86 | 0.9652 | 0.9903 | 0.9849 |
| 8 | 4d44e265954e | Fixed charge-pair offsets from call 4, with the residue-volume correction from call 7 | 13.63 | 19.59 | 0.9693 | 0.9902 | 0.9850 |
| 9 | 0e13fe8d9be5 | Put normalized residue volume directly inside the nonlinear size curve; otherwise as call 8 | 13.86 | 19.79 | 0.9686 | 0.9901 | 0.9849 |
| 10 | 3fdf2b0ce5d0 | Call 8 plus bounded internal salt-bridge compaction and excess-proton expansion | 14.22 | 20.07 | 0.9678 | 0.9895 | 0.9846 |

## Validation

Both `python3 check.py` and `python3 run.py verify_model.py` passed for the
final candidate, whose SHA prefix matches the model scored in call 8.
The latter checked 2,952 constructed peptide ions for determinism,
feature-order independence, finite positive outputs, increasing size as
residues are added, and the specified charge differences. No synthetic
inputs were used to fit or select coefficients.
