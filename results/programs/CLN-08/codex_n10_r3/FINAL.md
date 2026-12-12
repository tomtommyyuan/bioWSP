# Final hand-written model

`weights.py` implements `build(features, classes)` using NumPy only. All weights
are hand-set biological priors. No expression data were read, no model was
trained, and no optimizer, regression, or fitted threshold was used. Six fixed
biological models were compared using aggregate dev scores; the final source
was then evaluated once more to confirm the selected model's result.

## Score and biological rationale

For each selected gene, let `q[g] = clip(x[g], -3, 3)`. The score is

`score = weighted_mean(q[antiviral]) - 0.6 * weighted_mean(q[bacterial])`.

The 12 antiviral genes and their relative weights are:

- IFI27, IFI44L: 3 each.
- RSAD2, IFIT1, IFIT3, MX1: 2 each.
- OAS1, OAS2, IFI44, IFI6, ISG15: 1.5 each.
- USP18: 1.

These genes report the interferon response shared across many respiratory
viruses, including antiviral restriction, RNA recognition/translation control,
and interferon feedback. Combining several effectors reduces dependence on a
single transcript's kinetics or probe behavior.

The 10 bacterial-response genes and their relative weights are:

- IL1R2, HK3: 2 each.
- S100A12, MMP8, RETN: 1.5 each.
- IL1RN, LCN2, OLFM4, CD177: 1 each.
- CEACAM8: 0.5.

These report IL-1-associated inflammation, myeloid metabolic activation,
neutrophil antimicrobial activity, and emergency granulopoiesis. Their module
receives less weight because these processes can also accompany severe viral
illness. FCGR1A/B are excluded because interferon can induce them in viral
infection as well. Lymphocyte abundance and housekeeping genes are not used as
surrogates for infection type or technical normalization.

Weights are normalized within each module over genes that are present. With the
supplied feature list, the antiviral denominator is 22.5 and the bacterial
denominator is 13.0. Clipping bounds the influence of extreme gene measurements;
it does not remove ordinary batch offsets.

The permitted network realizes clipping exactly using
`clip(x, -3, 3) = x + relu(-x - 3) - relu(x - 3)`. It uses 22 genes and 44
hidden units, with bacterial/viral logits equal to `-score/2` and `score/2`.
The intercept is zero. Genes and classes are resolved by name; missing genes
are skipped, and an entirely absent panel produces a zero score. `build` is
deterministic and performs no file, network, or process operations.

## All observed dev results

Each evaluation used the same 36-patient dev set: 20 viral and 16 bacterial.
Sensitivity, specificity, and accuracy use the required threshold `score > 0`.

| Call | Model | AUPRC | AUROC | Accuracy | Sensitivity | Specificity | Predicted viral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 antiviral + 10 bacterial genes | 0.9375 | 0.9281 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 2 | 20 antiviral genes alone | 0.8857 | 0.8875 | 0.8333 | 0.800 | 0.875 | 50.0% |
| 3 | IFI27 and IFI44L alone | 0.8705 | 0.8469 | 0.7778 | 0.750 | 0.812 | 50.0% |
| 4 | Seven-gene host-response contrast | 0.8591 | 0.8375 | 0.7500 | 0.750 | 0.750 | 52.8% |
| 5 | **12 antiviral + 10 bacterial genes (selected)** | **0.9443** | **0.9313** | **0.8611** | **0.850** | **0.875** | **52.8%** |
| 6 | 12 antiviral + 18 bacterial genes | 0.9338 | 0.9219 | 0.8611 | 0.850 | 0.875 | 52.8% |
| 7 | Final source confirmation of call 5 | 0.9443 | 0.9313 | 0.8611 | 0.850 | 0.875 | 52.8% |

Seven of the ten allowed dev evaluations were used. `EXPERIMENTS.md` records the
candidate definitions and the order of the biological comparisons. The final
`weights.py` SHA-256 prefix reported by both check and eval is `72686262667d`.

## Verification and limits

`python3 check.py` passed. `python3 run.py verify_model.py` passed synthetic
checks of determinism, biological score directions, clipping, agreement with
the explicit score formula, gene/class reordering, missing-gene normalization,
and an entirely absent panel. None of these checks fitted any parameter.

The final model achieved the highest observed dev AUPRC among these candidates,
but the difference from the broader initial model is small. Class and laboratory
project are confounded in dev, and dev was used for model selection. Consequently
these results may be optimistic and do not establish performance in the hidden
second-batch test set. Pathway averaging and clipping are intended to reduce
sensitivity to individual-gene noise, but cannot guarantee batch transfer.
Illness timing, severity, blood-cell composition, and bacterial interferon
responses can all affect the score. The score is a ranking statistic, not a
calibrated probability; the zero threshold was not clinically calibrated.
