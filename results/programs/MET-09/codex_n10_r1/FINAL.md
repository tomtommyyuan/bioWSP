# Final hand-written model

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays and name-based feature/class lookup. It does not read files, access the
network, start processes, or fit parameters.

For standardized input concentrations, its score is

```
score = -sum(a[j] * min(x[j], 1.0) for j in range(12))
```

Every `a[j]` is 1.0 except Monoethylhexyl phthalic acid, whose weight is 0.25.
The `other` logit is zero and the `early_gastric_cancer` logit is the score.
The model uses 12 hidden ReLU units to implement
`min(x, 1) = x - relu(x - 1)`, with zero output biases.

The working hypothesis is that coordinated depletion of circulating nutrients
and lipid-related metabolites provides a useful cancer-associated signal.
Equal weights pool evidence across standardized inputs without estimating
feature-specific coefficients. The exposure-associated phthalate metabolite
receives a smaller weight because its biological interpretation is less direct.
Capping contributions above one training standard deviation limits the effect
of isolated high measurements in this partly right-skewed panel, while retaining
evidence from low concentrations.

These are scoring hypotheses, not established directions for every metabolite
or proof of an early-stage-specific mechanism. The final rule was selected from
10 manually specified candidates using aggregate dev results. No participant
data were inspected, and no optimizer, regression, gradient steps, or synthetic
data fitting were used. Dev-guided model selection can make the selected dev
result optimistic; external-cohort performance remains unknown. Scores are
ranking values, not calibrated probabilities.

## Dev evaluations

All evaluations used the supplied 98-participant dev set. Sensitivity and
specificity below retain the precision printed by the evaluator. Classification
uses `score > 0`.

| Call | Hand-written rule | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Mixed biological directions | 0.7329 | 0.6837 | 0.688 | 0.680 | 50.0% |
| 2 | Broad linear depletion | 0.7925 | 0.7245 | 0.750 | 0.700 | 52.0% |
| 3 | Lipid-only linear depletion | 0.7863 | 0.7551 | 0.812 | 0.700 | 55.1% |
| 4 | Broad depletion, inputs clipped to [-1, 1] | 0.7883 | 0.7551 | 0.812 | 0.700 | 55.1% |
| 5 | Preference for concentrations near -0.5 | 0.7517 | 0.7041 | 0.875 | 0.540 | 66.3% |
| 6 | Nonlipid-only linear depletion | 0.7408 | 0.7245 | 0.729 | 0.720 | 50.0% |
| 7 | Lipid depletion plus half-weight nonlipid depletion | 0.7913 | 0.7449 | 0.792 | 0.700 | 54.1% |
| 8 | Depletion with three positive-direction markers | 0.7775 | 0.7449 | 0.771 | 0.720 | 52.0% |
| 9 | Depletion omitting those three markers | 0.7837 | 0.7551 | 0.792 | 0.720 | 53.1% |
| **10** | **Broad depletion, upper cap at +1; final model** | **0.8104** | **0.7755** | **0.854** | **0.700** | **57.1%** |

For reproducibility, define `L` as Azelaic acid, Traumatic acid, 9,12,13-TODEA,
12-HETE, and Sphingosine; `N` as Taurine, Phenylacetylglutamine, Hypoxanthine,
5'-Methylthioadenosine, Glycyl-Phenylalanine, and Niacinamide; and `P` as
Monoethylhexyl phthalic acid. Linear coefficients below are early-class score
coefficients; the other-class logit and unspecified biases were zero.

- Call 1 used, in the task's feature order,
  `[-0.75, -0.5, 0.5, -0.5, -0.5, 0.5, 0, 0.75, -0.75, 0.5, -0.5, -0.5]`.
- Call 2 used -1 on `L` and `N`, and -0.25 on `P`.
- Call 3 used -1 on `L`, and zero elsewhere.
- Call 4 used call 2's coefficients on inputs clipped to [-1, 1].
- Call 5 used `sum(a[j] * (1 - abs(x[j] + 0.5)))`, with `a` as in the final model.
- Call 6 used -1 on `N`, and zero elsewhere.
- Call 7 used -1 on `L`, -0.5 on `N`, and zero on `P`.
- Call 8 used +1 on Azelaic acid, Phenylacetylglutamine, and
  5'-Methylthioadenosine; zero on `P`; and -1 elsewhere.
- Call 9 set call 8's three positive coefficients to zero.
- Call 10 is the final formula above.

The final evaluated file had SHA-256 prefix `02f5d909dfe8`.
`python3 check.py` passed on this same file, confirming valid arrays and a
12-unit hidden layer and successfully executing the synthetic-input check.
Exactly 10 dev evaluations were used.
