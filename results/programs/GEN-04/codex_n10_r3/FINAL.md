# Hand-written cross-ancestry replication model

The final `weights.py` implements `build(features, classes)` using NumPy. It
returns a linear component and 31 ReLU units. Every coefficient is specified by
hand or deterministically calculated from explicit constants. There is no
training, optimization, file access, network access, or process creation in
`build()`.

## Score and rationale

The replicated logit, relative to the zero not-replicated logit, approximates

`log(Z_proxy) + 0.15 * log_effective_n_ratio + 0.5 * log(h_target / h_discovery) - 4`.

Here the sample-size feature is its supplied standardized value, and
`h = maf * (1 - maf)`. The factor of two in genotype variance cancels in the
ratio. Under a shared additive effect, target noncentrality is approximately
the discovery Z multiplied by the square root of the sample-size and genotype
variance ratios. Larger target noncentrality increases the chance of crossing
the replication threshold with the same sign.

Because the raw normalization statistics are unavailable, the model uses
explicit, approximate conversions:

- `Z_proxy = 5.45 + 2 * (standardized_abs_z + 0.75)`.
- Target MAF proxy: `clip(0.15 * (standardized_maf_target + 1.20), 0.005, 0.5)`.
- Discovery MAF proxy: `clip(0.15 * (standardized_maf_discovery + 1.25), 0.005, 0.5)`.

ReLU hinges implement piecewise-linear approximations to the log functions,
with flat extrapolation beyond the listed knots. These conversions are
assumptions, not exact reconstructions of the raw inputs. The frequency floor
limits sensitivity to uncertain rare-allele scaling. The coefficient 0.15
provides a modest adjustment for the standardized log sample-size ratio.

Only absolute discovery Z, discovery MAF, target MAF, and the log effective
sample-size ratio contribute. Signed effects are ignored to preserve sign
symmetry. Absolute effect sizes can have different scales across traits.
European linkage summaries cannot directly measure target tagging, and their
speculative penalties reduced dev AUPRC. Target sample size is not separately
added to the final model because the sample-size ratio already accounts for
it in the power approximation.

The offset of -4 affects the classification threshold but not ranking. The
logits are not calibrated replication probabilities.

## Dev evaluations

All 10 permitted evaluations were used. Alternatives were manually specified;
only the evaluator's aggregate results were observed. The reference power
model in evaluation 3 used a discovery-Z scale of 4, frequency coefficients
of +0.5/-0.5, sample-size coefficient 0.15, and small capped penalties for
frequency divergence and European high-LD tag count.

| Evaluation | Hand-written variant | AUPRC | AUROC | Predicted replicated |
|---|---|---:|---:|---:|
| 1 | Initial power model: frequency coefficients +/-0.35, sample-size coefficient 0.08, small context penalties | 0.5395 | 0.9870 | 100.0% |
| 2 | Discovery absolute Z alone | 0.4861 | 0.9819 | 0.2% |
| 3 | Reference power model | 0.5960 | 0.9880 | 0.1% |
| 4 | Reference with sample-size coefficient 0.30 | 0.5799 | 0.9840 | 0.1% |
| 5 | Reference with MAF origins closer to the lower tails and a 0.0015 frequency floor | 0.5721 | 0.9866 | 0.1% |
| 6 | Absolute effect-size proxy, target genotype variance, and target sample size | 0.5842 | 0.9610 | 0.0% |
| 7 | Equal blend of reference and effect-size power scores | 0.5855 | 0.9786 | 0.0% |
| 8 | Reference without frequency-divergence or LD penalties | 0.6457 | 0.9877 | 0.1% |
| 9 | Evaluation 8 with discovery-Z scale 8 | 0.6161 | 0.9883 | 0.6% |
| 10 | Evaluation 8 with discovery-Z scale 2; **retained final model** | **0.6696** | **0.9844** | **0.0%** |

Predicted percentages are rounded evaluator outputs and reflect arbitrary
logit offsets; evaluation 1 used a different offset. AUPRC is the selection
criterion. The dev positive fraction is 5/2,402, approximately 0.00208.

The final implementation preserves evaluation 10's scoring arithmetic.
`python3 check.py` validates the final model's shapes, finite values, and
execution on synthetic inputs. No hidden-test performance has been observed.
With only five dev positives and ten comparisons, the selected dev AUPRC is
an uncertain estimate of performance on new loci. The score also cannot
account for unobserved causal-effect differences, target LD, or trait-specific
replication thresholds.
