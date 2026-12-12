# Final hand-written CTCF loop model

The final model is `weights.py`, evaluator SHA-256 prefix `dc16a486ad45`.
It has a linear component and five ReLU units. All coefficients were written
by hand. No optimizer, regression, gradient calculation, training, or access
to individual examples was used. Ten manually specified variants were evaluated
using the allowed aggregate dev feedback; the final variant had the highest
reported dev AUPRC.

## What it scores

The `not_called` logit is zero. The `called_loop` logit, and therefore the
ranking score, is the sum of the following terms:

| Feature or term | Coefficient |
|---|---:|
| Intercept | -8.0 |
| Each anchor's occupancy | +0.8 |
| Minimum anchor occupancy | +1.2 |
| Each anchor's motif bits and minimum motif bits | +0.025 each |
| Left motif orientation | +0.2 |
| Right motif orientation | -0.2 |
| Convergent orientation | +3.2 |
| Each absent-motif flag | -0.1 |
| Each tied-orientation flag | -0.15 |
| Log10 distance `d` | -2.5 |
| `relu(5.2 - d)` | -6.0 |
| `relu(d - 5.7)` | -3.0 |
| `relu(occupancy_left - 5.5)` | -0.4 |
| `relu(occupancy_right - 5.5)` | -0.4 |
| `relu(occupancy_min - 5.5)` | -0.6 |

Strong CTCF occupancy at both anchors supports stable barriers to cohesin
extrusion. The minimum-occupancy term makes a weak anchor costly. Above 5.5
in log1p enrichment, the occupancy contribution continues increasing at half
its previous slope, reflecting diminishing information from exceptionally
strong ChIP signal.

Convergent motifs receive the largest orientation bonus because inward-facing
CTCF sites preferentially arrest an extruding cohesin complex. Individual
orientation terms also favor inward-facing anchors when a pair is not fully
convergent. Motif strength has a small additional contribution because the
sites are already selected as CTCF peaks. Missing and ambiguous motifs receive
small penalties rather than being treated as proof against a loop.

Holding other features fixed, the distance contribution peaks near 158 kb.
Its slope with respect to log10 distance is +3.5 below that separation, -2.5
between about 158 and 501 kb, and -5.5 beyond about 501 kb. These are heuristic
priors motivated by resolution and focal-loop detectability at short distances,
and limited extrusion processivity at long distances. They do not reconstruct
the study's caller or assert that shorter or longer physical loops cannot form.

The occupancy and motif-strength terms are symmetric between anchors, and the
directional terms respect reversing the genomic axis and motif strands together.
The implementation looks up features and the positive class by name and returns
deterministic NumPy arrays without file, network, or process access.

## Dev results

All evaluations used 231,745 pairs, with 0.213% called loops. Values below are
exactly the rounded metrics printed by the evaluator. Every variant retained
the baseline motif coefficients and orientation coefficients of +0.2/-0.2.
An occupancy tuple lists left, right, and minimum coefficients. A short-distance
term is written as its coefficient times `relu(knee - d)`.

| Eval | Hand-written variant | AUPRC | AUROC | Sensitivity | Specificity | Predicted called |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Baseline: occupancy (0.8, 0.8, 1.2), convergence 2.2, distance -2.5, short term -4 at 4.7, intercept -8 | 0.0569 | 0.9382 | 0.006 | 0.9999 | 0.01% |
| 2 | Eval 1 with occupancy (1, 1, 2), convergence 3.0, intercept -15 | 0.0556 | 0.9335 | 0.010 | 0.9998 | 0.03% |
| 3 | Eval 1 with distance -4, short term -6 at 4.7, intercept -0.5 | 0.0472 | 0.9398 | 0.008 | 0.9999 | 0.02% |
| 4 | Eval 1 with short term -6 at 5.0 | 0.0663 | 0.9375 | 0.000 | 1.0000 | 0.00% |
| 5 | Eval 4 with short-distance knee 5.2 | 0.0714 | 0.9327 | 0.000 | 1.0000 | 0.00% |
| 6 | Eval 5 with convergence 3.2 | 0.0718 | 0.9311 | 0.002 | 1.0000 | 0.00% |
| 7 | Eval 6 with occupancy (0.4, 0.4, 2.0) | 0.0712 | 0.9303 | 0.002 | 1.0000 | 0.00% |
| 8 | Eval 6 with short-distance knee 5.4 | 0.0586 | 0.9194 | 0.000 | 1.0000 | 0.00% |
| 9 | Eval 6 plus -3 times `relu(d - 5.7)` | 0.0767 | 0.9408 | 0.002 | 1.0000 | 0.00% |
| 10 | Eval 9 plus diminishing occupancy returns above 5.5; final | **0.0795** | **0.9413** | **0.000** | **1.0000** | **0.00%** |

The final dev AUPRC is approximately 37 times the rounded class prevalence.
The intercept is a fixed offset, not probability calibration; the final
zero-threshold sensitivity and predicted-called share both round to zero.
Ranking is the task objective. Accuracy was not printed by the evaluator.
Dev results were used to select the model, so they are not an independent
estimate of its hidden-test performance. No hidden-test result was available.

## Validation

`python3 check.py` passed for the final file, reporting `W0 (2, 14)` and
`H=5`, with five nonzero entries in `W1`. Its synthetic-input checks completed
successfully. Exactly ten dev evaluations were used.
