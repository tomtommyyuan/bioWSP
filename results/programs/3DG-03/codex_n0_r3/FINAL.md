The final model is in `weights.py`. Its weights are hand-set constants; it uses
only NumPy and does not train, read files, access the network, or start processes
inside `build()`.

The detected-class score has a distance term, two promoter peak-presence terms,
and nine bounded histone-mark terms. A 19-unit ReLU layer implements the bounds
and a modest reduction in the proximity bonus at the shortest distances. The
not-detected logit is zero. Feature and class positions are resolved by name.

Distance is the strongest individual prior: its coefficient is -1.10 per
standardized unit of log distance, softening to -0.80 below -2 standardized
units. Polymer proximity and assay power motivate a decreasing score, although
CHiCAGO already models distance-dependent background. The softening avoids an
unrestricted extrapolation of the same slope at the closest end of the range.

Stronger H3K27ac contributes more than H3K4me1. Enhancer signals receive moderate
weights because every candidate already meets the two-mark enhancer criterion.
The nearly redundant joint enhancer coverage and H3K27ac coverage receive small
combined weight. Promoter activity supplies weaker supporting evidence, with
separate presence flags for the mean-imputed promoter signals. All histone
contributions saturate to limit the influence of extreme signal or coverage
values. Positive additive contributions at both ends favor active pairs without
requiring a promoter peak to be present.

The nominal score offset is -3.80 at zero-valued inputs with both flags absent.
It provides a conservative threshold for a rare detected class; it is not a
calibrated log odds estimate. This offset has no effect on AUPRC or AUROC.

These are biological and assay priors, not measured feature-label effects.
Missing architectural information, capture efficiency, and read depth limit
pair-specific discrimination. A low score means weaker evidence of detection,
not proof that the fragments never contact. No real examples, labels beyond
the task description, or evaluation feedback were used.

Validation passed with `python3 check.py` (valid shapes and values, 19 hidden
units) and `python3 run.py validate_weights.py`.
The latter checks synthetic distance ordering, monotone and bounded activity
effects, presence-flag behavior, name-based indexing, and determinism. Neither
command estimates predictive performance or fits any parameter.
