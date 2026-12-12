# Hand-written current-smoking model

`weights.py` defines `build(features, classes)` and returns all five permitted
numpy arrays. It uses 17 of the 63 CpGs and 32 ReLU units. Every parameter is a
fixed, manually chosen constant or an algebraic conversion of those constants.
The builder is deterministic and performs no file access, networking, process
execution, training, or fitting.

## Biological rationale

Lower methylation at **AHRR cg05575921** is a particularly strong, repeatedly
reported blood marker of tobacco exposure. It supplies approximately 48% of the
model's total strength when effects are expressed in the chosen smoking-shift
units, and remains linear so that it continues to distinguish strong signals.
Four other AHRR sites supply approximately 9% collectively.

The remaining evidence comes from smoking-associated hypomethylation at F2RL3
cg03636183, the chromosome 2 region represented by cg21566642/cg05951221/cg01940273,
cg06126421, GPR15 cg19859270, and four GFI1 sites. Two MYO1G sites have small
positive weights because smoking is associated with increased methylation there.
Correlated sites share modest total weights; GPR15, GFI1, and MYO1G contributions
are small because cell composition and exposure history can affect them.

The other 46 sites have exactly zero influence. In particular, the model avoids
using age markers such as ELOVL2, FHL2, KLF14, and TRIM59 as smoking proxies.

## Score

For each selected site, define

`evidence = direction * (beta - reference) / smoking_shift`.

The reference beta, smoking shift, and relative strength for each site appear
explicitly in `weights.py`. They are approximate biological anchors chosen by
hand, not measured cohort statistics or fitted coefficients. Secondary evidence
is clipped to `[-1, 2]`, limiting an extreme value's contribution. This is
represented exactly by two ReLU units per secondary site:

`clip(z, -1, 2) = -1 + relu(z + 1) - relu(z - 2)`.

The current-minus-never score is

`8 * (0.500 * primary_evidence + sum(secondary_strength * clipped_evidence) - 0.416)`.

The offset is 40% of the total strength, 1.040. It places the decision threshold
between the manually specified reference and smoking-shift profiles. It is not
calibrated to either cohort or to the training cohort's smoking prevalence.
Neither this offset nor the positive factor of eight changes AUROC. Symmetric
class logits encode the score and classes are located by name.

## Validation and limits

The supplied `python3 check.py` checks the model interface and synthetic-input
execution. `python3 run.py verify_model.py` additionally checks exact agreement
with the intended score formula, monotonic smoking-effect directions, zero
influence from unused sites, invariance to feature/class reordering, and
deterministic finite weights. These checks use no real samples and do not tune
parameters. Both commands completed successfully: the supplied checker reported
`CHECK OK`, and the additional algebraic checks reported `PASS`.

The expected ranking signal comes from concordant changes at established tobacco
exposure loci, with the strongest marker dominant. No cohort data, labels, or
performance feedback were accessed. Hidden-test AUROC, accuracy, sensitivity,
specificity, and predicted smoking share are unknown; cohort processing shifts,
light smoking, and individual exposure responses may affect performance. Scores
are ranking evidence, not calibrated smoking probabilities.
