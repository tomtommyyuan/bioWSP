# Final model

`weights.py` contains a deterministic, manually specified NumPy model with
`W0 (2, 13)`, `b (2,)`, `W1 (9, 13)`, `b1 (9,)`, and `W2 (2, 9)`.
The negative-class logit is zero; the positive-class logit is an additive
antepartum risk score with nine ReLU units. Feature and class positions are
resolved by name. The builder does not read files, use the network, or start
processes. No weights were fitted or optimized on real or synthetic records.

## Risk assumptions

- Pre-pregnancy diabetes adds approximately 1.00 to the score when present;
  pre-pregnancy hypertension adds approximately 1.35. These conditions can
  increase prematurity and neonatal respiratory morbidity. Their standardized
  binary jumps, 9.48 and 5.97, come from the task's feature table.
- BMI has a shallow U-shaped effect: `0.18 * BMI + 0.42 * relu(-0.70 - BMI)`
  on the standardized input. Low BMI can mark prematurity risk, while elevated
  BMI can mark metabolic and obstetric risks.
- Prior losses increase the score with diminishing increments and capped tails.
  For `PRIORDEAD`, the approximate first-count increment is 0.70, followed by
  0.15 for each of the next two; further counts add nothing. For `PRIORTERM`,
  the corresponding increments are 0.18, then 0.10 for each of the next three.
  Approximate count spacing is taken from the supplied standardized quantiles.
- Missing BMI adds 0.35; each missing history field adds 0.25; each missing
  pre-pregnancy risk flag adds 0.15. These are modest heuristic offsets for
  incomplete information, applied in addition to the supplied imputed values.
- Maternal age and prior-live-birth count have zero direct weight in the final
  model. The tested age and parity effects reduced development AUROC.

These are deliberately coarse clinical assumptions. They use only the supplied
antepartum inputs and contain no year, delivery, or neonatal information. The
2023 development comparison provides some evidence beyond the 2022 reference
year, but does not establish performance on the hidden 2024 data.

## Development results

All ten permitted evaluations were used. Each candidate was written manually;
only aggregate evaluator results were available for comparison.

| Call | Candidate | SHA-256 prefix | AUROC |
|---|---|---|---|
| 1 | Initial age/BMI curves, nulliparity and high-parity effects, disease and history | `bde4544b5e55` | 0.5791 |
| 2 | Younger-age emphasis and earlier high-parity rise | `23c1b8d498ca` | 0.5717 |
| 3 | Older-age emphasis, protective prior births, broader BMI effect | `6c7736305811` | 0.5723 |
| 4 | Disease, history, missingness, and BMI extremes; omit age and parity | `b0ea160bbeac` | **0.5869** |
| 5 | Call 4 with a simpler, broader U-shaped BMI curve; **selected** | `685070f82e91` | **0.5869** |
| 6 | Call 5 with stronger missingness offsets | `7e386c4ccda8` | 0.5868 |
| 7 | Call 5 with increasing prior-live-birth count risk | `7e72611967fa` | 0.5808 |
| 8 | Call 5 with stronger prior-termination effects | `659fdeabe6dc` | 0.5868 |
| 9 | Call 5 with mild risk at both maternal-age extremes | `b55f4c82e4e9` | 0.5801 |
| 10 | Disease, loss history, and missingness only | `4200030e9b4a` | 0.5743 |

The evaluator reported accuracy **0.9777**, sensitivity **0.000**, and specificity
**1.000** for every candidate, on 35,702 development births (796 positive).
The intercept of -4.2 is a manually chosen rare-outcome offset; it does not
affect AUROC. The model ranks risk but is not probability-calibrated, and its
default classification threshold identified no development positives. The
reported AUROC indicates modest discrimination; accuracy mostly reflects
class imbalance.

Calls 4 and 5 tied at the evaluator's four-decimal precision. Call 5 was selected
for its simpler nine-unit hidden layer. The final file exactly matches its
evaluated hash prefix, `685070f82e91`.

## Validation

- `python3 check.py`: passed for the final file, including sandbox, array-shape,
  value, and synthetic-input checks.
- `python3 run.py verify_model.py`: checks expected disease increments,
  diminishing and capped history effects, both BMI slopes, missingness,
  zero direct age/parity effects, deterministic output, and feature/class
  reordering using synthetic inputs only.
