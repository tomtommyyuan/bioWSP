# Final hand-written serum metabolite model

`weights.py` provides deterministic `build(features, classes)` using only numpy.
The final model is candidate 9, source SHA256 prefix `b819e87c8bac`.
Every coefficient and threshold was specified manually. There was no training,
regression, optimization, or access to patient-level data. Ten permitted aggregate
dev evaluations were used to compare and select hand-written candidates.

## Model

The adenocarcinoma-minus-benign score is

```
score(x) = -0.24 + sum_j c[j] * clip(x[j], -1, 1)
```

The two logits are minus and plus half this score. A 54-unit ReLU layer implements
the clipping exactly, through `clip(x,-1,1) = x - relu(x-1) + relu(-x-1)`.
Feature and class positions are looked up by name.

| Coefficient | Metabolites |
|---:|---|
| +0.20 | 2-Ketobutyric acid, pyruvic acid, lactic acid, hypoxanthine, xanthine |
| -0.30 | Kynurenine, serotonin, homo-L-arginine |
| -0.10 | Both pregnenolone sulfates; C8, C10:2, C8:1, and C10-OH acylcarnitines |
| -0.05 | Decanoylcarnitine (C10) |
| -0.20 | Alanine, dihydrothymine, arabinosylhypoxanthine, 3-chlorotyrosine, cyclohexaneacetic acid, choline sulfate, trimethylamine N-oxide, 1-methylnicotinamide, docosahexaenoic acid, ethyl 3-oxohexanoate, eleostearic acid |
| 0 | Ecgonine |

## Rationale and limits

The biological hypothesis combines increased glycolytic/redox-related organic
acids and purine turnover with depletion or redistribution of circulating amino
acid derivatives, lipids, and other metabolites. Serum concentrations need not
follow tumor intracellular concentrations; competing directions were therefore
considered explicitly. These signs are hypotheses, not established causal effects
or the original study's regression coefficients.

The final weighting reduces duplication from several related acylcarnitines and
two related steroid sulfates. Decanoylcarnitine receives an additional reduction
because its reported spread and negative tail are unusually large. Ecgonine is
omitted because its putative identity offers no persuasive endogenous cancer
mechanism. Directions for other unusual library identities remain especially
uncertain. Their inclusion uses the task's information that the study selected
these features; dev results favored retaining their contributions.

Clipping limits the influence of extreme abundances and possible residual batch
effects. The intercept approximates training class log-odds and has no effect on
AUROC. The score is not a calibrated probability.

## Development results

All evaluations used the provided 104-patient dev set (30 adenocarcinomas).
Sensitivity, specificity, and predicted-positive share use `score > 0`.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted cancer |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Initial broad biological priors; clip at 2 SD | 0.7428 | 0.7500 | 0.500 | 0.851 | 25.0% |
| 2 | Depletion direction for four ambiguous metabolites | 0.7896 | 0.7788 | 0.567 | 0.865 | 26.0% |
| 3 | Six central energy/purine markers only | 0.6608 | 0.6635 | 0.400 | 0.770 | 27.9% |
| 4 | Depletion markers only | 0.7649 | 0.7885 | 0.500 | 0.905 | 21.2% |
| 5 | Full model with alanine and purines negative | 0.7725 | 0.7885 | 0.567 | 0.878 | 25.0% |
| 6 | Alanine negative, purines positive | 0.8045 | 0.8077 | 0.633 | 0.878 | 26.9% |
| 7 | Equal signed weights, with two exceptions | 0.8473 | 0.8269 | 0.700 | 0.878 | 28.8% |
| 8 | Candidate 7, clip at 1 SD | 0.8536 | 0.8365 | 0.667 | 0.905 | 26.0% |
| **9** | **Reduce related lipid/steroid weights; emphasize three amino acid derivatives** | **0.8640** | **0.8558** | **0.667** | **0.932** | **24.0%** |
| 10 | Candidate 9, clip at 0.5 SD | 0.8495 | 0.8365 | 0.500 | 0.973 | 16.3% |

Candidate 9 had the highest observed AUROC and was restored exactly. Its threshold
results correspond to 20 true positives, 10 false negatives, 69 true negatives,
and 5 false positives. All candidate coefficient changes and source identifiers
are recorded in `dev_results.md`.

Repeated selection on this dev set makes its best score optimistic. Performance
on the hidden external-hospital test set remains unknown.

## Verification

`python3 check.py` passed, validating shapes, finite values, and sandbox execution.
`python3 run.py verify_model.py` also passed: synthetic feature directions,
saturation, baseline score, feature/class reordering, deterministic output,
and a matching source hash for the selected candidate. These checks use no real
patient data and do not fit any parameters.
