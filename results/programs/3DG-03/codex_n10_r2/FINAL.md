# Final hand-written contact model

`weights.py` implements a deterministic NumPy model with a linear term and
five ReLU units. Every coefficient and breakpoint was written by hand. No
training examples, fitted parameters, optimizers, or external information
were used. Ten permitted aggregate dev evaluations compared manual rules;
the final model had the highest observed dev AUPRC.

## Rules and rationale

Let `d` be standardized log10 distance. Define enhancer activity `E` as:

- 0.40 times joint H3K4me1/H3K27ac coverage;
- 0.05 times H3K4me1 coverage;
- 0.15 times H3K4me1 signal;
- 0.50 times H3K27ac signal.

Define promoter activity `P` as:

- 0.10 times H3K4me1 coverage and 0.40 times H3K27ac coverage;
- 0.15 times H3K4me1 signal and 0.35 times H3K27ac signal;
- 0.10 times the H3K4me1 presence flag and 0.40 times the H3K27ac presence flag.

All continuous quantities above are the supplied standardized features.
The score is exactly:

```text
-4 - 0.75 max(d, -1.5)
   + E + P
   - 0.30 abs(E - P + 0.20)
   - 0.50 max(E - 2.5, 0)
   - 0.50 max(P - 2.5, 0)
```

The `not_detected` logit is zero and the `detected` logit is this score.
Feature and class positions are resolved by name.

Genomic separation is a strong physical constraint on contact. However, the
target is CHiCAGO detection, whose background model already accounts for
frequent short-range collisions. The distance bonus therefore plateaus below
`d = -1.5`; this is a breakpoint on the standardized scale, not a claimed
physical boundary.

H3K27ac supplies the stronger activity evidence, with weaker support from
H3K4me1. Joint enhancer coverage already closely overlaps enhancer H3K27ac
coverage, so the separate latter feature receives zero weight to avoid
counting nearly the same measurement twice. Promoter presence flags distinguish
missing, mean-imputed signals from measured signals at the training mean.

The imbalance penalty favors activity supported at both fragments. The 0.20
offset qualitatively accommodates the uncentered promoter presence flags.
Very large activity values have diminishing returns: histone marks indicate
active chromatin but do not establish a particular enhancer's target. The
score remains nondecreasing in each used activity feature and nonincreasing
in distance.

These are hypotheses for ranking assay detections. A negative label does not
establish absence of contact, and neither the score nor its sigmoid is a
calibrated contact probability. The conservative -4 offset affects the
zero-threshold decisions but not AUPRC or AUROC.

## All dev results

The evaluator reported 17,753 pairs and 4.28% detected for every call. Rates
below retain the precision printed by the evaluator. Sensitivity and
specificity use `score > 0`.

| Call | Manual candidate | AUPRC | AUROC | Sensitivity | Specificity | Predicted detected |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Distance only, coefficient -1.5 | 0.0844 | 0.7180 | 0.034 | 0.9786 | 2.20% |
| 2 | Add activity signals, flags, and modest positive coverage | 0.1040 | 0.7442 | 0.130 | 0.9656 | 3.85% |
| 3 | Call 2 with distance coefficient -0.75 | 0.1107 | 0.7327 | 0.008 | 0.9964 | 0.38% |
| 4 | Call 3 with negative coverage terms, testing a fragment-size proxy hypothesis | 0.0845 | 0.6888 | 0.000 | 0.9985 | 0.14% |
| 5 | Positive coverage: enhancer joint and promoter H3K27ac coefficients 0.40 | 0.1254 | 0.7368 | 0.075 | 0.9896 | 1.32% |
| 6 | Call 5 with distance slope reduced to -0.25 below -1.5 | 0.1299 | 0.7376 | 0.055 | 0.9925 | 0.95% |
| 7 | Call 6 with the two principal coverage coefficients increased to 0.70 | 0.1282 | 0.7305 | 0.134 | 0.9768 | 2.79% |
| 8 | Call 6 plus balanced activity at both fragments | 0.1342 | 0.7431 | 0.037 | 0.9963 | 0.51% |
| 9 | Call 8 plus diminishing returns above activity 2.5 | 0.1353 | 0.7432 | 0.033 | 0.9969 | 0.44% |
| **10** | **Call 9 with a complete short-distance plateau; final model** | **0.1371** | **0.7436** | **0.029** | **0.9976** | **0.35%** |

Final dev AUPRC is approximately 3.2 times the dev prevalence. The evaluator
did not print accuracy, so no exact observed accuracy is claimed. The final
model was selected for AUPRC; call 2 had marginally higher AUROC. Selecting
among ten candidates can favor the dev chromosomes, and hidden-test
performance has not been measured.

## Verification

The permitted `python3 check.py` checks model construction, array shapes, and
synthetic execution. `python3 run.py verify_model.py` additionally checks the
explicit scoring formula, determinism, reordered feature/class names, finite
outputs, monotonicity, and the short-distance plateau on constructed inputs.
Both commands passed on the final model. These checks do not fit any weights
or access real examples.
