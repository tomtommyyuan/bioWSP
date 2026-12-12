# Final model

`weights.py` implements a hand-written six-metabolite score:

`score = 3 clip(lactate) + 1 clip(lactoyl phenylalanine) + 1.5 clip(hypoxanthine) + 0.75 clip(pyruvate) + 0.75 clip(succinate) + 0.75 clip(acetylcarnitine)`

Here every input is already standardized as specified in TASK.md, and
`clip(z) = min(1.5, max(-1.5, z))`. Acetylcarnitine is the feature `CAR_2:0`.
All other features have zero weight. The bias is zero. The class logits are
`[-score/2, score/2]` in the supplied class order. The model uses 12 ReLU units
to implement clipping exactly, with arrays shaped `(2,165)`, `(2,)`,
`(12,165)`, `(12,)`, and `(2,12)` for `W0`, `b`, `W1`, `b1`, and `W2`.
Feature and class positions are resolved by name.

## Biological rationale

- Lactate receives the greatest weight because exhaustive exercise rapidly
  increases glycolytic lactate production and its release into blood.
- Lactoyl phenylalanine can rise with exercise-associated lactate availability.
  It receives a smaller weight because its response also depends on precursor
  availability and formation kinetics, particularly this early in recovery.
- Hypoxanthine reflects purine breakdown during high ATP turnover, providing
  evidence beyond lactate metabolism.
- Pyruvate and succinate provide supporting evidence of accelerated glycolysis
  and altered mitochondrial metabolism during intense exercise.
- Acetylcarnitine can increase as acetyl groups accumulate during high metabolic
  flux, providing another supporting pathway.

Weights are relative confidence judgments per standardized unit, not estimates
of fold changes. Clipping limits the effect of extreme individual values and
lets several markers contribute. Values imputed near zero contribute little.
Markers with less direct immediate exercise responses, uncertain interpretation
in dried whole blood, or very low quantification coverage are omitted. The
balanced training classes motivate a zero intercept; ranking is the objective.

## Dev evaluations

Exactly 10 successful dev evaluations were used, each on the same 36 samples
from 18 participants. All candidates were manually specified; no training,
regression, optimizer, synthetic fitting, or sample-level data access was used.
Aggregate dev results informed manual candidate selection.

The initial core weights, in the order lactate, lactoyl phenylalanine,
hypoxanthine, pyruvate, succinate, acetylcarnitine, were
`[3, 3, 1.5, 0.75, 0.75, 0.75]`.

The broad candidate added malate `0.50`, fumarate `0.30`, alpha-ketoglutarate
`0.25`, citrate `0.15`, cis-aconitate `0.15`, inosine `0.35`, xanthine `0.35`,
alanine `0.35`, 2-hydroxybutyrate `0.15`, propionylcarnitine (`CAR_3:0`)
`0.15`, and uridine `0.15`.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted after |
|---|---|---:|---:|---:|---:|---:|
| 1 | Broad, clip ±1.5 | 0.8519 | 0.7778 | 0.889 | 0.667 | 61.1% |
| 2 | Initial core, clip ±1.5 | 0.8796 | 0.8333 | 1.000 | 0.667 | 66.7% |
| 3 | Initial core, linear | 0.8642 | 0.8333 | 1.000 | 0.667 | 66.7% |
| 4 | Lactate + lactoyl phenylalanine, weight 3 each, linear | 0.8241 | 0.7778 | 1.000 | 0.556 | 72.2% |
| 5 | Lactate only, weight 3, linear | 0.8580 | 0.7222 | 1.000 | 0.444 | 77.8% |
| 6 | Lactoyl phenylalanine only, weight 3, linear | 0.7068 | 0.6389 | 0.833 | 0.444 | 69.4% |
| 7 | Core with lactoyl phenylalanine reduced to 1, clip ±1.5; **selected** | **0.8858** | **0.8889** | **1.000** | **0.778** | **61.1%** |
| 8 | Call 7 with hypoxanthine 3, succinate 1.5, acetylcarnitine 1.5 | 0.8858 | 0.8889 | 1.000 | 0.778 | 61.1% |
| 9 | Call 8 weights, clip ±0.75 | 0.8796 | 0.8889 | 1.000 | 0.778 | 61.1% |
| 10 | Call 8 weights, clip [-1, 2] | 0.8765 | 0.8889 | 1.000 | 0.778 | 61.1% |

Calls 7 and 8 tied on the reported metrics. Call 7 was selected because it
retains the more conservative supporting weights and gives lactate the largest
individual coefficient. The final code is a cleanup of call 7 with the same
arrays and score. Its dev classifications were 18 true positives, 14 true
negatives, 4 false positives, and no false negatives at score > 0.

The dev set is small and was used for model selection, so these results are
not an independent estimate of hidden-test performance. No hidden-test results
were available.

## Verification

`python3 check.py` validates the final model's shapes, finite values, and sandbox
execution. `python3 run.py verify_model.py` verifies the compiled score against
the selected formula on synthetic inputs, including extreme values, reordered
features and classes, irrelevant-feature perturbations, and repeated builds.
The verification inputs are used only for assertions, never to choose weights.
Both verification commands passed on the final model (`weights.py` SHA-256
prefix `14d4a6a28e11`). No additional dev evaluation was run after the cleanup.
