# Final model: hand-set ddG of binding for single substitutions

`weights.py` is a one-hidden-layer model (H = 43). I set every weight by hand from what is published about
alanine scanning and interface hot spots. Nothing was fitted.

## What it computes (kcal/mol, positive means weaker binding)
- **Baseline 0.12**: a substitution away from the interface barely changes binding.
- **Loss tied to the wild-type residue and its buried surface (20 gated units)**: each wild-type residue type
  gets its own slope on `sasa_buried_A2`, the surface that the partner buries. Each slope is roughly a per-type
  alanine-scan average divided by that type's typical buried area. Trp is highest (0.017 per Å²), then Tyr,
  Asp, Phe, Arg and Ile/Leu. Ser and Ala are lowest (about 0.006). The gate is `relu(k*s + 50*onehot - 50)`. It
  equals `k*s` for the matching residue type and 0 for all others, because buried area is ≥ 0 and `k*s` stays
  below 50.
- **Correction for the new residue (17 gated units)**: the slopes above describe truncation to Ala. If the new
  side chain is large or similar to the old one (Phe, Tyr, Trp, Leu, Ile, Met, Arg, Lys, Gln…), it keeps part of
  the contacts, so the loss shrinks. Gly and Pro change the backbone, so they add damage (Pro also gets +0.35
  and Gly +0.15 as linear terms).
- **Smaller structural terms**:
  - an occlusion bonus when the residue is completely buried in the complex (buried area well above what
    stays exposed: the O-ring idea of hot spots);
  - +0.012 per partner atom within 5 Å, capped at 20 atoms;
  - a small term for a tightly packed own side (`own_side_atoms_8A` > 110);
  - a small term for being closer than 6 Å to the partner.
- **Global shrinkage**: all interface terms are multiplied by `SCALE = 0.75`. The target has a heavy positive
  tail, and MAE rewards pulling hot-spot-sized predictions toward the bulk.
- Temperature and interface size are not used.

## Why I expect it to work
For alanine scanning, the best simple predictors of interface ddG are buried surface and residue type, with
aromatics and Arg as hot spots. With the gating, the slope on burial depends on residue type without fitting
anything. Residues away from the interface get a prediction near the low baseline.

## Dev results (42 measurements, 4 homology groups)
| version | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|
| SCALE 0.85 (first version) | 0.678 | 1.036 | 0.211 | 0.418 | 0.483 |
| SCALE 1.00 | 0.704 | 1.057 | 0.179 | 0.412 | 0.484 |
| SCALE 0.70 | 0.673 | 1.037 | 0.209 | 0.402 | 0.482 |
| **SCALE 0.75 (final)** | **0.672** | **1.034** | **0.214** | **0.404** | **0.483** |

I used 4 of the 10 dev evaluations, and only to try the global shrinkage factor. Between 0.70 and 0.85 the
results barely change. I chose the middle value instead of chasing the dev minimum, so I didn't overfit 42 items
from 4 complexes. I did not score a constant baseline on dev, so I can't say how far below a trivial predictor
this model falls on dev.
