# Final model: hand-set interface-burial × residue-type ddG model

`weights.py` (sha256 37a5ab598eaa): one hidden layer with H = 45 gated ReLU units. No weight was fitted to data.

## What it does
1. **Interface burial score** (Å²-equivalents), computed from the wild-type structure:
   `z = 0.8·sasa_buried + 1.5·partner_atoms_5A − 0.15·sasa_bound − 5`.
   A residue away from the interface (nothing buried, no contacts) gets z ≤ 0 and adds nothing. Burial and
   close partner contacts raise z. Surface that stays solvent-exposed in the complex lowers it a little
   (O-ring idea: hot spots are shielded from solvent).
2. **Residue-specific slope.** Each wild-type residue gets its own ReLU unit. A large ±1000 gate on the one-hot
   inputs switches the unit off unless that residue is present, so the unit gives `k_wt · relu(z)`. The slopes
   follow alanine-scanning hot-spot statistics: Trp 0.017 > Tyr 0.015 > Arg/Phe/Ile 0.013 > Leu/Asp 0.012 > …
   > Ser 0.006 kcal/mol per Å². X→Ala and X→non-Ala substitutions use separate units. Non-alanine
   substitutions get 0.6× the slope, because the new side chain often keeps some of the contacts.
3. **Small additive terms:**
   - an extra penalty for mutating to Gly (+0.25) or Pro (+0.5), for the backbone cost;
   - +0.3 for a charge reversal (|Δcharge| = 2);
   - a long-range electrostatics term for removing Asp, Glu, Lys or Arg. It is about 0.2–0.3 kcal/mol at
     contact distance and falls to zero about 12 Å from the partner.
4. **Overall factor and intercept:** all slopes are multiplied by 1.15, and the intercept is +0.12 kcal/mol.
   This is below the training mean because MAE rewards predicting the median of a right-skewed target.

Example outputs: buried hot-spot Trp→Ala gives about 2.7; a typical interface Tyr→Ala or Arg→Ala about 1.5; a
peripheral Lys→Ala about 0.6; a non-interface residue 0.12.

## Why I expect it to work
Most of the data are alanine scans (86% of mutants are Ala). For these, the change in binding energy depends
mainly on how much of the residue's surface the partner buries and on which side chain is removed. Aromatic and
Arg residues at well-packed, solvent-shielded positions carry most of the binding energy. Gating by burial keeps
non-interface residues near zero, which is where most items lie. That matters for MAE.

## Dev results (42 measurements; 4 of 10 evaluations used)
| variant | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|
| slope factor 0.85, intercept 0.12 | 0.703 | 1.064 | 0.168 | 0.401 | 0.479 |
| **slope factor 1.15, intercept 0.12 (final)** | **0.699** | **1.055** | **0.182** | **0.401** | **0.479** |
| slope factor 1.15, intercept 0.30 | 0.714 | 1.045 | 0.197 | 0.401 | 0.479 |
| burial score weighted more on contacts and occlusion | 0.709 | 1.047 | 0.194 | 0.358 | 0.489 |

The dev set is small (42 items, 4 complex groups), so I kept to a few principled checks rather than tuning
further. The differences between variants are within noise. The model ranks dev items moderately well
(Spearman 0.40). Its MAE stays near 0.7 because a few large hot-spot values dominate the error.
