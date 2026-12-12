# Final CTCF occupancy model

`weights.py` contains the final deterministic NumPy `build(features, classes)`.
It returns the specified two-class model with 64 ReLU units. Every weight is
hand-written or calculated from explicit biological priors; no training data,
sequence examples from the dataset, optimizers, external files, or network
access are used by `build()`.

The retained model is evaluation **8**, with SHA-256 prefix **d7151347b27e**.
Its dev **AUPRC is 0.8658** and **AUROC is 0.9664**. At score > 0,
sensitivity is **0.651**, specificity **0.9856**, and **9.59%** of sites are
predicted occupied. These are development-set results, not hidden-test results.

## What the model does

- Uses local DNase signal as the principal evidence of accessible chromatin.
  The 101 bp signal contributes positively; motif-scale signal has a small
  negative coefficient conditional on surrounding signal, representing a
  possible footprint. Broad 1 kb signal is subtracted to favor local enrichment.
- Gives additional credit for DNase peak overlap and penalizes distance from
  the nearest peak. Piecewise-linear terms reduce the influence of extremely
  high DNase signal, which can reflect accessible sites bound by other factors.
- Scores the oriented 20 bp sequence using explicit, approximate CTCF base
  preferences, emphasizing the conserved central recognition sequence. The
  weakly conserved ends receive less weight. These preferences are a biological
  approximation, not the exact HOCOMOCO matrix, which was not supplied.
- Uses two ReLU terms to soften penalties for very weak sequence matches and
  limit the extra reward for a strong motif when DNase support is weak. A small
  sequence contribution remains even at zero accessibility.
- Uses 60 additional units to detect strong neighboring motifs in either
  orientation, at displacements -34 through -20 and +20 through +34. Each adds
  a modest bonus. This reflects the label definition: a candidate can be
  occupied because it lies within the ChIP peak of a neighboring bound site.

These rules combine sequence affinity with cell-specific chromatin evidence.
They should transfer across genomic blocks because they use neither genomic
coordinates nor chromosome identity. The model does not infer unobserved DNA
methylation or use ChIP measurements as inputs. Its zero threshold was chosen
by hand; scores are ranking values rather than calibrated probabilities.

## All dev evaluations

The dev set has 14,470 sites, 12.80% occupied. All ten allowed evaluations were
used to compare manually specified biological hypotheses. No automated search
or parameter fitting was performed. Each row describes a change from the
preceding model unless another baseline is stated.

| Eval | Model/change | AUPRC | AUROC | Sensitivity | Specificity | Predicted occupied |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Accessibility-only baseline | 0.7922 | 0.9582 | 0.710 | 0.9801 | 10.82% |
| 2 | Add approximate CTCF sequence preferences | 0.8317 | 0.9524 | 0.686 | 0.9832 | 10.24% |
| 3 | Emphasize surrounding DNase signal and local enrichment | 0.8342 | 0.9508 | 0.678 | 0.9841 | 10.06% |
| 4 | Soften very weak motif penalties | 0.8341 | 0.9512 | 0.678 | 0.9841 | 10.06% |
| 5 | Strengthen the central motif; reduce end weights | 0.8316 | 0.9399 | 0.686 | 0.9847 | 10.11% |
| 6 | Limit strong-motif reward by DNase support | 0.8566 | 0.9659 | 0.652 | 0.9855 | 9.61% |
| 7 | Reduce influence of exceptionally high DNase signal | 0.8657 | 0.9664 | 0.651 | 0.9856 | 9.59% |
| **8** | **Add nearby motif detection; retained final model** | **0.8658** | **0.9664** | **0.651** | **0.9856** | **9.59%** |
| 9 | Partial DNase peak credit near boundaries; neighbor range narrowed to ±33 | 0.8656 | 0.9669 | 0.652 | 0.9851 | 9.65% |
| 10 | Start from eval 8; remove residual central sequence influence at zero DNase | 0.8605 | 0.9655 | 0.638 | 0.9857 | 9.41% |

The benefit of neighboring motifs was only 0.0001 AUPRC and is uncertain.
Selecting among ten dev results can make the selected score optimistic; no
hidden-test performance is claimed.

## Validation

- `python3 check.py` passed on the restored final model and confirmed its hash
  matches evaluation 8. Shapes include W0 (2, 409) and a 64-unit hidden layer.
- `python3 run.py verify_model.py` passed using constructed inputs only. It
  checked stronger scores for accessible versus closed consensus sites, lower
  scores after core substitutions or increased broad background, bonuses for
  either neighboring-motif orientation, deterministic builds, and invariance
  to feature/class list reordering.

No additional dev evaluation was used after restoring the final model.
