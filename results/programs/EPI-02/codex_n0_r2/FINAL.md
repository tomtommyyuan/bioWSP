This model combines 15 established smoking-associated blood methylation
markers. All parameters were specified by hand, without training, fitting,
network access, or access to individual samples or labels.

The evidence weights are 48% AHRR, 18% the chromosome 2 region near ALPPL2,
10% F2RL3, 8% the region near IER3, 8% GFI1, 5% GPR15, and 3% MYO1G.
The strongest individual marker, AHRR cg05575921, receives 40%. Smoking
increases the score through lower methylation at the first six groups and
higher methylation at the two selected MYO1G probes. Correlated probes
share their region's weight. The other 48 features, including canonical
age markers such as ELOVL2 and FHL2, have zero weight.

For a marker with the supplied typical beta interval [low, high], its
evidence is (high - beta)/(high - low) for hypomethylation and
(beta - low)/(high - low) for hypermethylation. These intervals provide
fixed scale references; they are not estimates of class-specific means.
Each evidence value is capped at -0.25 and 1.25. This preserves linear
behavior throughout the supplied interval and limits the influence of
extreme values outside it. Thirty explicitly constructed ReLU units
implement the caps exactly.

The current-smoker minus never-smoker logit is the weighted evidence sum
minus 0.30. This threshold is a hand-selected convention, not a calibrated
probability or a validated diagnostic cutoff; it does not affect AUROC.
The model emphasizes well-replicated smoking signals and uses supporting
loci to reduce dependence on one probe. Excluding age markers should help
avoid reliance on cohort-specific age differences. Cross-cohort processing
differences and blood cell composition can still affect performance.

Validation uses only the permitted shape/value checker and constructed
inputs to check biological direction, unused-feature invariance, and
feature/class ordering. No real-data performance is available, and no
AUROC, accuracy, sensitivity, or specificity is claimed.
