# Final model: hand-set ddG model for single substitutions at human protein-protein interfaces

`weights.py` builds a one-hidden-layer ReLU model (H = 29). No weight was fitted. Every number is a constant
I chose from what is known about alanine scanning and interface energetics.

## What it does
- **Baseline.** The bias is small (0.05), and the wild-type and mutant one-hots add small offsets. Wild-type
  Gly, Pro, Trp and big hydrophobic residues get slightly positive offsets. A new Gly (+0.25) or Pro (+0.45)
  gets a backbone penalty. Substitutions away from the interface therefore come out near 0.1–0.3 kcal/mol,
  close to the training median of 0.27.
- **Residue-gated buried-area units (20 units).** Each unit is `relu(sasa_buried + 400*wt_r - 400 - 5)`, so it
  only passes the surface the partner buries when the replaced residue is of type r. Its output weight is a
  per-residue "kcal/mol per Å² buried". The values follow alanine-scanning hot-spot statistics: Trp, Tyr, Asp,
  Ile and Arg are highest (0.011–0.015). Phe, His, Leu, Pro and Met are in the middle. Ser, Ala, Gln, Lys and
  Glu are lowest (0.007–0.0085).
- **Contact and geometry units.**
  - Closeness to the partner: `relu(7 - min_dist)`, which also covers second-shell residues.
  - Number of partner atoms within 5 Å, above 4.
  - An "O-ring" bonus for residues that are well buried and occluded from solvent in the complex.
  - A small term for residues packed in their own side's core, where a change in folding can show up as a
    change in binding.
- **Non-alanine replacements.**
  - The new side chain keeps part of the lost contacts. How much it keeps grows with buried area and shrinks
    with the number of heavy atoms lost, so Y→F or R→K counts as less severe than →Ala.
  - A larger residue at a buried site gets a steric-clash term.
  - A charge change of either sign at the interface gets a penalty, scaled by burial.
- **Global scale 0.6.** Everything except the bias is multiplied by 0.6. This shrinks the predictions toward
  the centre, which suits an MAE target when correlation is only moderate.
- **Not used:** temperature, interface size and hydropathy difference get no weight.

## Why I expect it to work
Most of the measurements are substitutions to Ala. For these, ddG is known to rise with how much side-chain
surface the partner buries, and with the residue type: aromatics, Arg and Asp are hot spots, and small polar
residues are not. Residues away from the interface stay near zero. The shrinkage keeps the errors on uncertain
items small, which is what MAE rewards.

## Dev results (42 measurements, 3 of the 10 allowed evaluations used)
| version | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|
| scale 1.0 | 0.788 | 1.129 | 0.063 | 0.344 | 0.514 |
| **scale 0.6 (final)** | **0.671** | **1.028** | **0.224** | 0.344 | 0.514 |
| scale 0.45 | 0.701 | 1.068 | 0.162 | 0.344 | 0.514 |

The only thing I took from the dev set was the global scale, chosen from three values; the per-residue
constants were not changed after looking at dev. The dev set is small (42 items from 4 complex groups), so the
hidden-test MAE could differ noticeably. `probe.py` is a helper that prints predictions for hand-made example
inputs.
