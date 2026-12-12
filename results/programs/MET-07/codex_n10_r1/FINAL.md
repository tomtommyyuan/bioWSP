# Final model

`weights.py` implements `build(features, classes)` using only deterministic
NumPy operations and hand-written constants. It reads no files, starts no
processes and uses no network. No training, regression, optimization or
patient-level data inspection was performed. Aggregate dev feedback was used
to select among manually specified biological hypotheses.

The score is

```
score = log(31 / 16) + sum_j w[j] * clip(x[j], -2, 2)
```

There are 29 contributing metabolites; the other 34 receive zero weight.
The required architecture implements clipping exactly with two ReLU units per
contributing metabolite, for H = 58. The two logits are -score/2 for
`not_wasting` and +score/2 for `wasting`. Feature and class names determine
their positions. The intercept uses the supplied training class prevalence
and does not affect AUROC. The score is a ranking heuristic, not an estimated
clinical probability.

## Biological rationale

- **Muscle turnover:** positive creatine and tau-methylhistidine, negative
  creatinine, and a small negative pi-methylhistidine contribution. These
  encode muscle breakdown and reduced muscle mass, with a weak adjustment
  for meat-associated methylhistidine exposure. Renal function and diet can
  also affect these concentrations.
- **Amino-acid release:** positive branched-chain amino acids, alanine,
  tyrosine and several other amino acids represent proteolytic release that
  exceeds their consumption. Negative histidine and tryptophan encode
  inflammation-associated depletion, while negative glutamine represents
  consumption by tumour, immune cells and gluconeogenesis. The balance of
  release and consumption is uncertain; the dev results favored release
  over the initial broad depletion hypothesis.
- **Energy metabolism:** ketones, adipate, acetylcarnitine, lactate and
  pyruvate contribute positively; carnitine and citrate negatively.
  This group has a multiplier of 0.25 because fasting, intake and sample
  handling can affect these signals independently of wasting.
- **Supporting stress signals:** quinolinate, 2-aminobutyrate,
  pyroglutamate and hypoxanthine contribute positively, with a group
  multiplier of 0.5 because their association with wasting is indirect.

Muscle and amino-acid groups have multipliers of 1.0. All base coefficients
and group multipliers were set by hand. Saturation at two standardized units
limits the influence of an unusually high or low individual concentration.

## Dev evaluations

The dev set contains 15 patients, including 9 positives. Six of the ten
permitted evaluation calls were used: five candidates and one confirmation
of the cleaned final implementation. No hidden-test results were available.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Broad amino-acid depletion, linear | 0.0370 | 0.4667 | 0.778 | 0.000 | 86.7% |
| 2 | Amino-acid release, bounded; all group multipliers 1 | 0.9444 | 0.9333 | 0.889 | 1.000 | 53.3% |
| 3 | Same release weights, linear | 0.9444 | 0.9333 | 0.889 | 1.000 | 53.3% |
| 4 | Release, bounded; muscle 0.5, amino acids 1.5, energy 0.25, stress 0.5 | 0.9630 | 0.9333 | 0.889 | 1.000 | 53.3% |
| 5 | Release, bounded; muscle 1, amino acids 1, energy 0.25, stress 0.5 | **0.9815** | **0.9333** | **0.889** | **1.000** | **53.3%** |
| 6 | Final implementation of call 5 | **0.9815** | **0.9333** | **0.889** | **1.000** | **53.3%** |

The final model correctly classified 8 of 9 wasting patients and all 6
non-wasting patients at score > 0. The reported AUROC corresponds to 53 of
54 positive-negative comparisons. Because this small dev set informed model
selection, its performance is not an independent estimate of generalization.

## Validation

- `python3 check.py`: passed for the final file, with W0 (2, 63), b (2,),
  W1 (58, 63), b1 (58,), and W2 (2, 58).
- `python3 run.py verify_model.py`: passed checks on 381 constructed profiles,
  covering exact clipping behavior at boundaries and outside them, reordered
  features/classes, determinism, finite values and parameter shapes.
- `python3 eval_dev.py`: confirmed the final metrics above. The evaluator
  reported final `weights.py` SHA-256 prefix `a4ace4bf354f`.
