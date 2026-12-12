The model is a hand-specified, bounded smoking-evidence score using 17 of the
63 CpGs. All other CpGs have zero weight. It uses 34 ReLU units to implement
per-marker clipping; there is no training, fitting, data access, or randomness.

Lower methylation increases the score at AHRR, the 2q37 region near ALPPL2,
F2RL3, cg06126421, GFI1, and GPR15. Higher methylation increases it at the two
MYO1G sites. These directions reflect established blood methylation associations
with smoking. Age markers such as ELOVL2, FHL2, and the other clock-associated
sites are excluded to avoid relying on an unknown relationship between age and
smoking in the test cohort.

The manually assigned region weights sum to one:

| Region | Weight |
|---|---:|
| AHRR | 0.450 |
| 2q37 near ALPPL2 | 0.220 |
| F2RL3 | 0.150 |
| cg06126421 at 6p21 | 0.065 |
| GFI1 | 0.060 |
| GPR15 | 0.040 |
| MYO1G | 0.015 |

AHRR cg05575921 alone receives 0.365. It is a particularly strong and replicated
smoking marker. Other sites provide supporting evidence, while correlated
neighbors share a limited region weight. GPR15 and MYO1G receive modest weights
because blood cell composition can contribute to their smoking associations.

For each selected site, the beta range supplied in TASK.md defines a scale.
Hypomethylated-marker evidence is `(upper - beta) / (upper - lower)`;
hypermethylated-marker evidence is `(beta - lower) / (upper - lower)`.
Each is clipped to `[-0.25, 1.25]`. This leaves the supplied range and a margin
on either side linear, while bounding the effect of extreme probe values.
The ranges are used as supplied constants, not as class-specific estimates.

The current-smoker logit is `10 * (weighted_evidence - 0.27)`; the never-smoker
logit is zero. The positive scale and constant offset do not change AUROC.
The 0.27 decision threshold is a hand-chosen heuristic, and the logits are not
calibrated probabilities. Cross-cohort preprocessing shifts can affect both
ranking and threshold-based performance.

The expectation of useful ranking comes from concordant, independently
replicated smoking associations across several loci, with the largest weight
on AHRR. No real-data performance has been measured or inferred from the
synthetic checks.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The latter checks all 17 smoking-effect
directions, invariance to changes in all 46 unused features, saturation of an
extreme GPR15 value, score signs for constructed endpoints, correct behavior
under reordered feature/class lists, and deterministic builds.
