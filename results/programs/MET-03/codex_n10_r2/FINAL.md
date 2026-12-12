# Final model

`weights.py` implements a deterministic, hand-written two-marker score:

```text
score = 3 * clip(x[Lactic_acid], -1.5, 1.5)
      + 3 * clip(x[Hypoxanthine], -2.0, 2.0)
```

The inputs are already standardized log2 concentrations. The other 163
metabolites have zero weight. Four ReLU units implement the clipping exactly,
using `clip(z, -a, a) = z - relu(z-a) + relu(-z-a)`. The logits are
`[-score/2, score/2]` in before/after class order; both class biases are zero.
Feature and class positions are looked up by name.

Lactate reflects rapid glycolytic flux during exhaustive exercise. Hypoxanthine
reflects adenine nucleotide breakdown during high ATP demand. These provide
complementary evidence from two pathways. Both are expected to rise, although
purine release and clearance vary with sampling time. Hypoxanthine was quantified
in all training samples; lactate was quantified in 87%. Near-zero imputation
therefore allows the available marker to contribute when the other is missing.

Equal positive weights avoid an elaborate physiological effect-size assumption.
The common factor of three does not affect ranking or the zero decision threshold.
Clipping limits the influence of extreme concentrations; lactate has the tighter
limit because its supplied dispersion is particularly large (2.33 doublings).
No additional centering, concentration rescaling, or threshold fitting is used.
All parameters are explicit constants. `build()` uses only numpy and its supplied
names; it reads no files, starts no processes, and uses neither randomness nor a
network. No model was trained or numerically fitted, including on synthetic inputs.

# Development evaluations

All ten permitted calls were used. Candidate coefficients were manually specified
from physiological hypotheses; aggregate dev scores were used to compare those
candidates. No individual samples, labels, predictions, or participant information
were inspected. All candidates used symmetric clipping at 2.0, except lactate at
1.5. Values below are exactly as reported by the evaluator.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted after |
|---|---|---:|---:|---:|---:|---:|
| 1 | Broad 14-marker physiology signature | 0.8549 | 0.8611 | 1.000 | 0.722 | 63.9% |
| 2 | Lactate + lactoyl-phenylalanine | 0.8302 | 0.7778 | 1.000 | 0.556 | 72.2% |
| 3 | Lactate alone | 0.8580 | 0.7222 | 1.000 | 0.444 | 77.8% |
| 4 | Lactoyl-phenylalanine alone | 0.7068 | 0.6389 | 0.833 | 0.444 | 69.4% |
| 5 | Candidate 1 without lactoyl-phenylalanine | 0.8549 | 0.8611 | 1.000 | 0.722 | 63.9% |
| 6 | Lactate + TCA intermediates | 0.8117 | 0.8056 | 1.000 | 0.611 | 69.4% |
| 7 | Lactate + hypoxanthine + inosine + xanthine | 0.8920 | 0.8333 | 1.000 | 0.667 | 66.7% |
| 8 | Candidate 7 + pyruvate + acetylcarnitine + alanine | 0.8735 | 0.8056 | 0.889 | 0.722 | 58.3% |
| 9 | Hypoxanthine alone | 0.8704 | 0.8056 | 0.778 | 0.833 | 47.2% |
| **10** | **Lactate + hypoxanthine, equal weights (final)** | **0.8920** | **0.8056** | **0.944** | **0.667** | **63.9%** |

Candidate 10 ties candidate 7 for the highest dev AUROC and uses fewer markers.
It was retained for that simplicity; accuracy was not the selection objective.
At score > 0, its results correspond to 17/18 post-exercise samples and 12/18
resting samples classified correctly. These are selection-set results from only
18 participants, not an independent estimate of hidden-test performance.

For reproducibility, candidate 1 used lactate 3, lactoyl-phenylalanine 2.4,
hypoxanthine 1.6, succinate 0.8, pyruvate 0.7, acetylcarnitine 0.6, malate 0.45,
fumarate 0.35, inosine 0.35, alpha-ketoglutarate 0.25, alanine 0.25, citrate 0.2,
xanthine 0.2, and cis-aconitate 0.15. Candidates 2–5 kept the relevant weights.
Candidate 6 used lactate 3, succinate 2, fumarate 0.75, malate 0.75,
alpha-ketoglutarate 0.5, citrate 0.25, and cis-aconitate 0.25. Candidate 7 used
lactate 3, hypoxanthine 2.5, inosine 0.5, and xanthine 0.25. Candidate 8 added
pyruvate 0.75, acetylcarnitine 1, and alanine 0.25. Candidate 9 used
hypoxanthine 2.5. Candidate 10 uses the formula above.

# Validation

`python3 check.py` validates the final arrays and sandbox execution.
`python3 run.py verify_model.py` checks physiological score direction, either
marker acting alone, invariance to unrelated inputs, bounded extreme-input
scores, name-based feature/class reordering, and determinism on synthetic inputs.
