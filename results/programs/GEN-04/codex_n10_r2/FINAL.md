The final model is in `weights.py`. It is a deterministic, hand-written NumPy
model with W0 shape (2, 18), b shape (2,), W1 shape (28, 18), b1 shape (28,),
and W2 shape (2, 28). `build(features, classes)` indexes inputs and outputs by
name. It performs no training, file access, network access, or process creation.

The replicated-class logit is a heuristic approximation to log statistical
power; the not-replicated logit is zero. Its score combines:

- A monotonically increasing, piecewise linear approximation to
  `log(t - 1/t)`, where `t = abs_z_discovery + 2.45` in standardized-input
  coordinates. The offset is an approximate scale reconstruction from the
  supplied discovery quantiles and the genome-wide significance threshold.
  Inverse-t shrinkage discounts discovery selection inflation most strongly
  for weaker leads. The curve is constant below its first knot and continues
  with a positive slope above its last knot.
- `0.10 * log_effective_n_ratio`, favoring greater relative target sample size.
  This is a conservative manual coefficient because the raw log-ratio
  standard deviation is unavailable.
- One quarter of the difference between target and discovery log genotype
  standard deviations: `0.25 * (g_target - g_discovery)`, where each g
  approximates `0.5 * log(p * (1-p))`. MAF is reconstructed approximately from
  its standardized value using the reported quantiles and its biological
  range. The discovery mapping is `(x + 1.20) / 6.48`, and the target mapping
  is `(x + 1.16) / 6.38`. Piecewise linear curves flatten below approximate
  MAF 0.01 and above 0.5. Reducing this adjustment limits sensitivity to the
  unknown standardization constants and possible overlap with effective-N
  information.
- A constant offset of -2.5, which has no effect on ranking or AUPRC.

The scientific motivation is the shared-effect approximation
`|Z_target| ≈ |Z_discovery| * sqrt(N_target/N_discovery) * sqrt(h_target/h_discovery)`,
where `h = 2*p*(1-p)`. Greater expected target signal raises the chance of
passing the stringent significance threshold in the discovery direction.
The actual model deliberately attenuates uncertain frequency adjustments.
The ReLU layer represents fixed analytic curves; it is not learned.

Only absolute discovery Z, effective-N ratio, and the two MAF features receive
nonzero weights. Signed effects provide no preferred replication direction.
Discovery P values largely duplicate Z. Raw effect magnitudes depend on trait
units, while European LD and local hit density are ambiguous proxies for
cross-population transfer. Their exploratory additions did not improve dev
AUPRC. No individual real examples or labels were inspected, and no optimizer,
regression, or synthetic-data fitting was used.

Ten dev evaluations were used, including final confirmation. The first nine
evaluated manually specified alternatives; the final choice retained the best
displayed AUPRC and used a simpler, less sensitive rare-frequency curve.

| Call | Hand-written candidate | AUPRC | AUROC | Predicted replicated |
|---|---|---:|---:|---:|
| 1 | Absolute discovery Z alone | 0.4861 | 0.9819 | 30.0% |
| 2 | Log discovery Z, N-ratio coefficient 0.10, full MAF correction | 0.4311 | 0.9831 | 0.1% |
| 3 | Log discovery Z and N ratio, without MAF correction | 0.4905 | 0.9847 | 0.1% |
| 4 | Candidate 3 with quarter-strength MAF correction | 0.5281 | 0.9864 | 0.1% |
| 5 | Candidate 4 with bounded frequency-gap, LD, and local-support terms | 0.5057 | 0.9861 | 0.1% |
| 6 | Candidate 4 with stronger N-ratio coefficient 0.25 | 0.5248 | 0.9816 | 0.2% |
| 7 | Candidate 4 with modest inverse-Z selection shrinkage | 0.5282 | 0.9865 | 0.1% |
| 8 | Candidate 7 blended with a 20% effect-magnitude power approximation | 0.5172 | 0.9841 | 0.0% |
| 9 | Candidate 7 with MAF curves flattened below 0.01; final architecture | 0.5282 | 0.9865 | 0.1% |
| 10 | Final model confirmation after explanatory comment cleanup | 0.5282 | 0.9865 | 0.1% |

Final validation succeeded with `python3 check.py` and
`python3 run.py verify_model.py`. The latter uses constructed inputs only and
checks the intended monotonic ranking directions, deterministic construction,
sign symmetry, correct handling of reordered feature/class names, and finite
scores on extreme inputs. The final evaluated weights file has reported
SHA-256 prefix `a1e1cff63b3f`.

Final dev AUPRC is 0.5282 and AUROC is 0.9865 on 2,402 leads with five positives.
The dev positive rate is approximately 0.00208. These are development results,
not a hidden-test estimate: five positives make candidate comparisons unstable,
and selection among several candidates can produce optimistic dev performance.
The tiny difference between calls 4 and 7 is not evidence of a reliable gain.
The logits are ranking scores, not calibrated probabilities; the reported
predicted-positive percentage depends on the arbitrary score offset.
