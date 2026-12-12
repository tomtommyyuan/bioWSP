# Final handwritten model

`weights.py` provides a self-contained, deterministic NumPy `build(features, classes)`.
It scores a participant as:

```text
score = -sum(clip(x[i], -1.5, 1.5) for i in the 12 metabolites)
logit(other) = 0
logit(early_gastric_cancer) = score
```

Lower standardized concentrations therefore increase the score. All metabolites
receive equal weights. The two clipping thresholds are manually chosen standard
deviation units, not estimated quantiles. The model uses 24 ReLU units through
the identity `-clip(x, -1.5, 1.5) = 1.5 - relu(x+1.5) + relu(x-1.5)`.
`W0` is zero; the early-cancer bias is 18, which is the algebraic clipping offset,
not a fitted decision threshold. At an all-zero input, the score is zero.

## Rationale

The starting hypothesis was a broad circulating-metabolite depletion pattern,
potentially reflecting changes in nutrient use, lipid turnover, and redox
metabolism. This is a qualitative prior, not a claim that every metabolite is
universally reduced in early gastric cancer. Equal weighting is appropriate as a
simple baseline because the inputs are already standardized and no individual
effect sizes are available. Clipping caps each feature's contribution at 1.5,
limiting the influence of extreme concentrations and possible cohort shifts.

The baseline received dev AUROC 0.7983. Before further successful evaluations,
nine alternatives were written in `model_candidates.py`: clipping, excluding the
phthalate marker, reducing the combined weight of potentially correlated lipid
markers, emphasizing selected metabolic pathways, and penalizing extreme
depletion as a possible advanced-disease pattern. All coefficients and thresholds
were hand-chosen round constants. Dev results selected among these fixed
candidates; there was no optimizer, regression, gradient update, or parameter
fitting, including on synthetic inputs.

Equal weighting with clipping at -1.5 and +1.5 had the highest observed dev AUROC
and was retained. This gives a modest empirical reason to expect useful ranking,
but the dev set contains only 98 participants and was used for model selection.
External-cohort AUROC and performance against each individual negative subgroup
remain unknown.

## All dev results

Metrics are recorded as printed by `eval_dev.py`. Accuracy, sensitivity,
specificity, and predicted-positive share use the fixed rule `score > 0`.
Clipping is at [-1.5, 1.5] unless stated otherwise.

| Evaluation | Handwritten candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Equal weights, linear | 0.7983 | 0.7551 | 0.792 | 0.720 | 53.1% |
| **2** | **Equal weights, clipped; final** | **0.8025** | **0.7653** | **0.812** | **0.720** | **54.1%** |
| 3 | Exclude phthalate, linear | 0.7908 | 0.7245 | 0.750 | 0.700 | 52.0% |
| 4 | Exclude phthalate, clipped | 0.7933 | 0.7551 | 0.812 | 0.700 | 55.1% |
| 5 | Reduced lipid weights, linear | 0.7779 | 0.7449 | 0.771 | 0.720 | 52.0% |
| 6 | Reduced lipid weights, clipped | 0.7842 | 0.7449 | 0.771 | 0.720 | 52.0% |
| 7 | Consumption-pathway emphasis, clipped | 0.7812 | 0.7653 | 0.812 | 0.720 | 54.1% |
| 8 | Lipid emphasis, clipped | 0.7963 | 0.7449 | 0.792 | 0.700 | 54.1% |
| 9 | Equal weights, clipped, low-tail penalty | 0.7958 | 0.7653 | 0.812 | 0.720 | 54.1% |
| 10 | Equal weights, clipping at [-0.75, 1.5] | 0.7913 | 0.7449 | 0.771 | 0.720 | 52.0% |

There were exactly 10 scored dev evaluations. An earlier attempt to import the
candidate helper from `weights.py` failed before scoring because the build
sandbox did not expose that module. The evaluator explicitly marked that attempt
as uncounted. All subsequent evaluated models were self-contained.

## Verification

The supplied `python3 check.py` passed for the final model, reporting 24 hidden
units and source hash `e1f4dc4ea854`. The additional permitted command
`python3 run.py verify_model.py` passed on 135 synthetic inputs, checking the
clipping identity, boundary and extreme values, determinism, and feature/class
reordering. It also confirmed that every final weight array exactly matches evaluated candidate
2, whose evaluated source hash was `d455985684df`; only the implementation was
simplified afterward. No participant-level data were read.
