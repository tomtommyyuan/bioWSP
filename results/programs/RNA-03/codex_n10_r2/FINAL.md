# Hand-written RBFOX2 binding model

The final `weights.py` implements `build(features, classes)` with 25 convolutional
filters of widths 1–25. All parameters are hand-specified constants. Construction
is deterministic and uses numpy, with no file access, network access, process
creation, training, or parameter fitting.

The final model achieved **AUPRC 0.4370** and **AUROC 0.7002** on the 3,965-window
dev set. The random-ranking AUPRC baseline is approximately 0.20. All 10 permitted
dev evaluations were used. The final model is the candidate from evaluation 10,
with reported `weights.py` SHA-256 prefix `a11f61cb8dac`.

## What the model does

- **Direct recognition:** exact GCAUG detection carries the main binding signal;
  an upstream U adds evidence for the canonical UGCAUG site. Max pooling detects
  presence, and mean pooling scaled by the number of scanned positions counts
  sites, providing a modest bonus for multiple binding opportunities.
- **Imperfect sites:** two hand-written position-specific penalty filters give
  graded scores to near-matches. Terminal G and the GC portion are strongly
  constrained. Explicit, weaker GCUUG and GAAUG filters represent secondary
  recognition sequences.
- **Position:** every valid motif start is scanned. Additional filters give a
  modest bonus within a broad central region, allowing contacts tens of bases
  away from the peak centre.
- **Sequence context:** weak GGG, GUGUG, and UUUU presence/count features represent
  possible contributions from RBFOX-associated hnRNP proteins. GU fraction and
  the mean activation of GU-rich eight-base segments provide broader context.
  These are biological heuristics, not evidence that a particular partner binds
  any individual window.
- **Immediate flanks:** GCAUGU and UGCAUGU receive small additional bonuses. A
  25-base filter rewards GU content in the ten bases on either side of an intact
  GCAUG core. A core mismatch completely disables that filter's activation.

The not-enriched score is zero; the bound score is a weighted sum of these
features with a fixed intercept of -2. The model is intended for ranking. Its
zero-score classification cutoff is not calibrated to the 20% bound prevalence,
which explains the high sensitivity and low specificity at that cutoff.

Direct RNA recognition should transfer across genes and cell lines. Contextual
features may depend more on cellular conditions. Dev-based candidate selection
does not establish performance on the hidden HepG2 test set.

## Dev results

Each candidate was constructed manually and validated with `python3 check.py`
before evaluation. Only aggregate dev metrics were observed; no sequences or
per-window predictions were available. Changes below are relative to the
referenced candidate, not necessarily the preceding row.

| Evaluation | Candidate | AUPRC | AUROC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Exact canonical motifs, counts, broad central bonus | 0.3592 | 0.6418 | 0.2976 | 0.9281 |
| 2 | 1 + graded recognition and secondary motifs | 0.3926 | 0.6510 | 0.4161 | 0.8421 |
| 3 | 2 + weak U-content features | 0.4008 | 0.6459 | 0.4451 | 0.7985 |
| 4 | 3 + stronger, nested central bonuses | 0.3946 | 0.6469 | 0.4565 | 0.7850 |
| 5 | 3 with more emphasis on GCAUG core than upstream U | 0.4032 | 0.6462 | 0.4502 | 0.7973 |
| 6 | 5 + GGG, GUGUG, UUUU context | 0.4247 | 0.6818 | 0.6066 | 0.6561 |
| 7 | 6 + GU-rich eight-base segments | 0.4328 | 0.6942 | 0.7125 | 0.5637 |
| 8 | 7 with GU-content features replacing U-content features | 0.4364 | 0.7003 | 0.8537 | 0.3203 |
| 9 | 8 + GGGG, UGGUG, GUUGU context | 0.4351 | 0.7007 | 0.8991 | 0.2128 |
| **10** | **8 + immediate motif-flank features; final** | **0.4370** | **0.7002** | **0.8537** | **0.3203** |

The final candidate's gain over evaluation 8 is small and should not be
interpreted as a demonstrated generalization improvement.

## Validation

- `python3 check.py`: passed for the final model, including shapes, values, and
  synthetic inference.
- `python3 run.py verify_model.py`: passed synthetic checks for canonical versus
  secondary/disrupted recognition, repeated-site bonuses, central versus edge
  placement, detection at all 96 valid hexamer starts, exact-core flank gating,
  and deterministic construction. No fitting is performed by this script.
