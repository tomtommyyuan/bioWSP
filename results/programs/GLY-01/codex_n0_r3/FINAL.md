The final model is in `weights.py`. Its deterministic `build(features, classes)` returns NumPy arrays for the specified architecture, with 29 active glycan features and 58 fixed ReLU units. Every coefficient is hand specified; nothing is trained or fitted, and `build()` performs no file access, network access, or process execution.

The HCC-minus-cirrhosis score is

```
log(310 / 112) + sum_j a[j] * clip(x[j], -2.5, 2.5)
```

The coefficients `a` combine seven biological contrasts, explicitly listed in the source:

| Contrast | Hand-set strength |
|---|---:|
| Fucosylated triantennary versus putatively bisected biantennary glycans | 1.00 |
| Highly branched versus biantennary complex glycans | 0.65 |
| Fucosylation within triantennary compositions | 0.30 |
| Fucosylation within biantennary compositions | 0.30 |
| Additional fucose, emphasizing the frequently detected triantennary peak | 0.20 |
| Fucosylation within tetraantennary compositions | 0.15 |
| Nonfucosylated triantennary versus putatively bisected biantennary glycans | 0.15 |

The dominant contrast is motivated by the serum glycan pattern underlying the GlycoHCCtest: greater fucosylated triantennary abundance relative to bisected, fucosylated biantennary abundance in HCC versus cirrhosis. Additional contrasts reflect increased branching and altered fucosylation in HCC-associated serum glycoproteins. Several sialylation states contribute, reducing dependence on one peak. Because cirrhosis itself alters fucosylation and immunoglobulin glycosylation, the model emphasizes relative structural-family patterns. Oligomannose and many ambiguous or sparsely detected compositions receive zero weight. The two sparsely detected difucosylated biantennary features have small final coefficients, 0.01 and 0.03.

Each contrast has coefficients summing to zero, which cancels a uniform shift across the standardized features before clipping. Clipping limits extreme values and imputation-related effects; the hidden layer implements only this fixed cap. These choices aim to improve transfer between centres, but cannot guarantee it.

Composition measurements do not resolve branching isomers, bisecting GlcNAc, or core versus antennary fucose. Structural assignments here are hypotheses, and standardized-feature contrasts are not literal glycan area ratios. The reported training class counts supply the constant offset; it does not affect AUROC and does not establish probability calibration.

Validation passed with `python3 check.py` and `python3 run.py validate_model.py`. The synthetic checks cover finite and deterministic arrays, feature/class reordering, capped contributions, cancellation of a common abundance level, intended marker directions, and an unused-feature control. No patient data or performance feedback were accessed, and no AUROC, accuracy, sensitivity, or specificity estimate is available.
