The final model is the self-contained `build(features, classes)` in
`weights.py`. It implements the hand-written `log_enrichment` hypothesis
with 56 ReLU units. Its dev AUPRC was **0.2136**, the highest of the ten
predeclared candidates; its dev AUROC was **0.8849**. The dev set contains
80 boundaries among 29,497 bins, for a positive rate of approximately
0.0027. Hidden-test performance was not measured.

The model rewards concentrated local CTCF and RAD21 binding. Bound CTCF can
stall cohesin-mediated loop extrusion, and RAD21 occupancy supplies evidence
that cohesin is present. A local excess over the wider genomic neighborhood
is a plausible marker of an insulation boundary. Partial subtraction of the
wider-window occupancy reduces scores for diffusely occupied regions while
retaining some credit for their local binding. Motif density contributes only
a small amount because sequence matches alone do not establish occupancy or
insulation. These aggregated features cannot resolve motif orientation or
the exact position of a binding site within the 50 kb local window.

Raw units are handled explicitly. Multiplying a density by 50 converts it
to an equivalent number of peaks in 50 kb. The 100 kb radius window has four
times the area along the genome of the 25 kb radius window, so its signal sum
is divided by four before comparison. Reference signal scales are 100 for
CTCF and 50 for RAD21, reflecting the roughly twofold difference in their
supplied ranges. A further factor of two sets the first nonlinear knot at
two local peaks or comparable signal. These are hand-selected reference
scales, not fitted normalizations.

Let `L(z)` be the continuous piecewise-linear interpolation of `log(1+z)` at
`z = 0, 1, 2, 4, 8, 16, 32, 64`, held constant above 64. This provides
diminishing returns for occupancy and limits extreme assay outliers. Each
of eight transformed occupancy features uses seven ReLU units, for a total
of 56. The score is -6 plus the following contributions:

| Feature | Contribution |
|---|---:|
| `ctcf_peak_density_25kb` | `L(25*x)` |
| `ctcf_signal_sum_25kb` | `0.5*L(x/200)` |
| `ctcf_peak_density_100kb` | `-0.6*L(25*x)` |
| `ctcf_signal_sum_100kb` | `-0.3*L(x/800)` |
| `rad21_peak_density_25kb` | `L(25*x)` |
| `rad21_signal_sum_25kb` | `0.5*L(x/100)` |
| `rad21_peak_density_100kb` | `-0.6*L(25*x)` |
| `rad21_signal_sum_100kb` | `-0.3*L(x/400)` |
| `ctcf_motif_density_25kb` | `2.5*x` |
| `ctcf_motif_density_100kb` | `-1.25*x` |

The boundary-class logit receives this score; the other logit is zero.
Feature and class indices are resolved by name. The constant -6 is a nominal
rare-event offset and has no effect on ranking. The logits are not calibrated
probabilities: the evaluator reported 0.0% predicted boundaries at its
default threshold for the selected model. AUPRC uses the continuous scores.

All ten candidate definitions and their constants were written before the
first successful dev evaluation. They are preserved in `hand_candidates.py`.
There was no training, optimization, regression, or fitting to synthetic
examples. Dev feedback was used only to select among those fixed candidates.
The aggregate results were:

| Dev call | Candidate | AUPRC | AUROC | Predicted boundary |
|---:|---|---:|---:|---:|
| 1 | `balanced_occupancy` | 0.0812 | 0.9289 | 5.7% |
| 2 | `local_occupancy` | 0.0949 | 0.9141 | 3.6% |
| 3 | `peak_density` | 0.0572 | 0.9194 | 7.4% |
| 4 | `signal_strength` | 0.1383 | 0.9398 | 9.8% |
| 5 | `robust_signal` | 0.0690 | 0.9257 | 10.4% |
| 6 | `log_occupancy` | 0.0811 | 0.9293 | 0.0% |
| 7 | `linear_enrichment` | 0.1551 | 0.8875 | 1.0% |
| 8 | **`log_enrichment` (selected)** | **0.2136** | **0.8849** | **0.0%** |
| 9 | `cooccupancy` | 0.0957 | 0.9269 | 2.4% |
| 10 | `cohesive_clusters` | 0.0704 | 0.9240 | 3.6% |

Ten scored dev evaluations were used. One earlier invocation failed before
scoring because a local helper module could not be imported; the evaluator
explicitly marked it as not counted. The model was then made self-contained.
Selection on this small dev set does not establish hidden-test performance.

Final validation passed with `python3 check.py`: `W0` has shape `(2, 10)`,
`b` has shape `(2,)`, `W1` has shape `(56, 10)`, `b1` has shape `(56,)`, and
`W2` has shape `(2, 56)`. The final source SHA-256 prefix reported by the
checker is `1eec0ea8bfda`.

`python3 run.py verify_model.py` also passed. It confirmed that every final
array is exactly equal to the selected dev-evaluated candidate, that builds
are deterministic and finite, and that feature/class reordering preserves
scores. Explicit synthetic examples confirmed that stronger focal binding
ranks above weaker focal binding, focal binding above diffuse binding with
the same local occupancy, and joint CTCF/RAD21 binding above CTCF alone or
motif-only evidence. No real examples were accessed for these checks.
