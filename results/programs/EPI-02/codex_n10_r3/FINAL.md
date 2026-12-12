# Hand-written current-smoking model

`weights.py` implements a deterministic linear score using six established
blood methylation markers. It uses numpy, performs no fitting, and neither
reads files nor accesses the network or starts processes in `build()`.
The optional hidden layer is omitted. Features and classes are located by name.

The score is

    score = sum(importance * (reference_beta - beta) / decrease) - 0.35

| CpG | Locus | Reference beta | Assumed decrease | Importance |
|---|---|---:|---:|---:|
| cg05575921 | AHRR | 0.85 | 0.15 | 0.40 |
| cg03636183 | F2RL3 | 0.73 | 0.10 | 0.18 |
| cg21566642 | 2q37 / ALPPL2 region | 0.51 | 0.10 | 0.14 |
| cg06126421 | 6p21 | 0.83 | 0.15 | 0.15 |
| cg19859270 | GPR15 | 0.94 | 0.04 | 0.08 |
| cg09935388 | GFI1 | 0.87 | 0.12 | 0.05 |

All numbers are rounded biological assumptions specified before the dev
evaluation, not fitted coefficients or measured cohort means. Smoking is
associated with lower blood methylation at these sites, so lower beta values
increase the score. AHRR receives the largest importance, with independent
loci contributing supporting evidence. GPR15 and GFI1 receive smaller
importance because their signals can depend on blood cell composition.
The assumed decreases put the sites on comparable exposure scales.

The other 57 features have zero weight. This excludes age markers and avoids
assigning effects to sites whose smoking association is less certain.
The score is split symmetrically between the two class logits so that
`logits[current_smoker] - logits[never_smoker]` equals the formula above.
Reference values and the threshold affect the intercept only, and therefore
do not affect AUROC.

## Validation and dev results

`python3 check.py` passed: W0 has shape (2, 63), with 12 nonzero entries.
Only one of the ten permitted dev evaluations was used; no weights were
changed after seeing its result.

| Evaluation | AUROC | Accuracy | Sensitivity | Specificity | Predicted smoker |
|---|---:|---:|---:|---:|---:|
| 1: final six-marker linear model | 1.0000 | 0.9821 | 0.973 | 1.000 | 64.3% |

On the 56-person dev set, these results correspond to 36 true positives,
19 true negatives, one false negative, and no false positives.

The known directions of association and the use of several loci support
transfer to another blood cohort. Nevertheless, perfect dev ranking does
not establish hidden-test performance: the hidden cohort has different
participants and preprocessing. Neither hidden-test data nor individual
dev observations were accessed.
