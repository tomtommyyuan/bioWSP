# Hand-written promoter–enhancer contact model

`weights.py` implements a deterministic NumPy model with the required linear
skip connection and 18 ReLU units. Every coefficient and cap was chosen by
hand. There is no training, fitting, file access, network access, process
creation, or randomness in `build()`.

The `not_detected` logit is zero. The `detected` logit, and therefore the
ranking score, is

    -4.05 - 1.35 * log10_distance
    + 0.12 * bait_h3k4me1_present
    + 0.38 * bait_h3k27ac_present
    + sum(weight * clip(feature, lower, upper)).

All continuous quantities above are in the supplied standardized units.
The capped contributions are:

| Feature | Weight | Lower cap | Upper cap |
|---|---:|---:|---:|
| other_end_enhancer_fraction | 0.10 | -0.85 | 2.50 |
| other_end_h3k4me1_fraction | 0.04 | -2.00 | 1.00 |
| other_end_h3k27ac_fraction | 0.04 | -0.85 | 2.50 |
| other_end_h3k4me1_signal | 0.16 | -2.50 | 2.00 |
| other_end_h3k27ac_signal | 0.32 | -1.50 | 2.50 |
| bait_h3k4me1_fraction | 0.08 | -1.10 | 2.00 |
| bait_h3k27ac_fraction | 0.16 | -0.50 | 2.50 |
| bait_h3k4me1_signal | 0.12 | -2.50 | 2.50 |
| bait_h3k27ac_signal | 0.24 | -2.00 | 2.50 |

## Biological and assay rationale

Genomic separation is the strongest prior: physical contact frequency
generally decays with distance, and finite sequencing depth limits detection
of distant contacts. A linear penalty on log distance represents a power-law
prior on relative odds. CHiCAGO adjusts for distance-dependent background,
so this is a qualitative detection prior, not an exact model of its score.
Distance remains monotone across the entire input range.

Histone marks provide weaker evidence of a compatible active regulatory
environment. H3K27ac receives more weight than H3K4me1 because acetylation
more directly supports current activity. Both enhancer and promoter activity
can raise the score, while absent promoter peaks contribute no presence
bonus. Mean-imputed promoter signals are zero and have zero signal contribution.

Every candidate already passes an enhancer-mark filter, so mark presence
alone cannot establish a specific contact. Coverage terms are small;
overlapping-enhancer coverage and H3K27ac coverage share only 0.14 total
weight because their reported distributions are almost identical. Fold
enrichment receives more weight, but all histone terms saturate to keep
extreme peaks from dominating the distance prior. The supplied percentiles
guide broad cap locations, without estimating distributions or fitting weights.

The score describes detection propensity, not proof of regulation or absence
of physical contact. It does not invent gene identity, loop orientation,
domain boundaries, fragment lengths, or read evidence from the available
features. No extra adjustment is made for zero-read pairs, which are excluded
from this task.

The intercept gives a conservative operating point for a rare class. It is
not a calibrated probability estimate and has no effect on ranking metrics.
Chromosome transfer is supported by using only shared biological measurements
and distance, although predictive performance remains unknown without labels.

## Validation

Both permitted checks passed:

- `python3 check.py`: valid finite weights, `W0` shape `(2, 12)`, and 18
  hidden units; synthetic inference completed successfully.
- `python3 run.py verify_model.py`: distance monotonicity, saturation and
  direction of histone effects, presence-mask behavior, feature/class
  reordering, finite weights, and deterministic construction all passed.

These checks use synthetic inputs only. They do not estimate AUPRC or AUROC
or tune weights. No real-data evaluation was available.
