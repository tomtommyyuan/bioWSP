# Hand-written CTCF loop model

The final `weights.py` is evaluation 10, with dev **AUPRC 0.0790** and
**AUROC 0.9347**. It uses the prescribed linear term plus seven ReLU units.
Every coefficient and breakpoint was written manually. Dev scores were used
to compare the ten hand-written alternatives below; no training, regression,
optimizer, or access to individual real examples was used. All ten permitted
dev evaluations were consumed. Hidden-test performance is unknown.

## Final scoring rule

Let `d` be log10 distance, `oL`, `oR`, and `om` the occupancy features,
`mL`, `mR`, and `mm` the motif bit scores, `sL` and `sR` the motif directions,
and `c` the convergent-orientation flag. Define
`h(z) = max(z, 0)` and `cap(m) = min(m, 18)` for the nonnegative motif scores.
The `not_called` logit is zero. The `called_loop` logit, hence the score, is:

```text
-3.8
- 2.4*d - 4.8*h(log10(150000) - d)
+ 0.4*(oL + oR) + 1.0*om
- 0.3*(h(oL - 5.5) + h(oR - 5.5)) - 0.6*h(om - 5.5)
+ 0.025*(cap(mL) + cap(mR)) + 0.05*cap(mm)
+ 0.45*sL - 0.45*sR + 2.8*c
```

The implementation resolves feature and class indices by name and returns
deterministic float64 NumPy arrays. It reads no files, starts no processes,
and uses no network inside `build()`.

## Biological rationale and scope

- Convergent CTCF motifs favor arrest of extruding cohesin at both ends.
  The orientation contribution is +3.7 for convergence, 0 for tandem
  motifs, and -0.9 for divergence. Individual inward directions provide
  partial evidence when the other direction is unavailable.
- Both anchors must be occupied. The minimum occupancy gets the largest
  individual coefficient, so a strong site cannot fully compensate for a
  weak partner. Above occupancy 5.5, additional signal still helps but less.
- Motif strength supplies modest evidence beyond measured occupancy. Its
  contribution saturates at 18 bits. Missing matches have zero bit scores
  and unknown directions; there is no hard exclusion for missing motifs.
  The absence and rare strand-tie flags have zero direct weights. Tied
  directions remain a limitation of this simple model.
- The distance contribution peaks at 150 kb, with slopes +2.4 below and
  -2.4 above that point in log10-distance units. This combines a prior for
  harder detection of very short loops with decreasing long-range looping
  propensity. The breakpoint is a heuristic, not a reconstruction of the
  published caller's exclusions or resolution.

The score is invariant to reflecting the chromosome: swap the anchors and
reverse both motif directions. It uses no chromosome identity or coordinates
beyond the supplied distance, which supports application to other chromosomes.
The target is inclusion in a published callset, not physical contact itself.
The intercept is a conservative hand-set offset, not probability calibration;
ranking was the objective. At score > 0, the final model's reported dev
called fraction rounds to 0.00%, as shown below.

## All observed dev results

Each evaluation used 231,745 pairs at a reported called-loop prevalence of
0.213%. The final AUPRC is about 37 times this constant-score baseline.
Metrics below retain exactly the evaluator's displayed precision. Model
changes are relative to the indicated earlier evaluation.

| Eval | Hand-written alternative | AUPRC | AUROC | Sensitivity at >0 | Specificity at >0 | Predicted called |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Initial model: distance flat below 60 kb; orientation weights 0.3, -0.3, 1.8; occupancy weights 0.55, 0.55, 1.6 | 0.0585 | 0.9380 | 0.000 | 1.0000 | 0.00% |
| 2 | Eval 1 with orientation weights 0.45, -0.45, 2.8 | 0.0601 | 0.9391 | 0.045 | 0.9990 | 0.11% |
| 3 | Eval 2 with distance peaking at 80 kb, slopes +2.4 and -2.4 | 0.0655 | 0.9387 | 0.036 | 0.9994 | 0.07% |
| 4 | Eval 3 without occupancy saturation | 0.0630 | 0.9381 | 0.055 | 0.9991 | 0.10% |
| 5 | Eval 3 with distance peaking at 150 kb | 0.0770 | 0.9354 | 0.012 | 0.9999 | 0.01% |
| 6 | Eval 5 with distance peaking at 250 kb | 0.0684 | 0.9270 | 0.000 | 1.0000 | 0.00% |
| 7 | Eval 5 with occupancy weights 0.25, 0.25, 2.2 and hinge penalties 0.1, 0.1, 1.6 | 0.0762 | 0.9345 | 0.012 | 0.9999 | 0.01% |
| 8 | Eval 5 with motif-strength contributions removed | 0.0737 | 0.9425 | 0.002 | 1.0000 | 0.00% |
| 9 | Eval 5 with occupancy weights 0.8, 0.8, 2.4 and hinge penalties 0.6, 0.6, 1.5 | 0.0715 | 0.9325 | 0.221 | 0.9965 | 0.40% |
| **10** | **Eval 5 with occupancy weights 0.4, 0.4, 1.0 and hinge penalties 0.3, 0.3, 0.6; final model** | **0.0790** | **0.9347** | **0.000** | **1.0000** | **0.00%** |

The reference intercept formula was
`-7.5 + 2.4*5.5 - occupancy_weight_sum*4.5 - motif_weight_sum*14`,
with motif weight sum 0.10 except in evaluation 8, where it was zero.
Offset changes do not affect AUPRC or AUROC.
The evaluator did not print accuracy; for the final model it is approximately
99.787%, inferred from the rounded prevalence, sensitivity, and specificity. That high
accuracy reflects class imbalance, not useful binary classification.

## Verification

`python3 check.py` **passed** for the final model (SHA-256 prefix
`b850b190cac1`), checking its arrays and synthetic execution.
`python3 run.py audit_model.py` **passed**, checking deterministic construction, feature and
class ordering, strand-reflection symmetry, convergence preference, the
distance peak, increasing occupancy with diminishing returns, and motif
saturation. These checks use synthetic examples only and perform no fitting.
