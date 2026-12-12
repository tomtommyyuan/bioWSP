# Final hand-written model

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays and two ReLU units. It performs no file access, network access, process
execution, training, regression or optimization. Coefficients were written by
hand from biological hypotheses; the ten permitted aggregate dev evaluations
were used to compare those hypotheses. No individual gene measurements or
labels were accessed.

Let A be standardized Avana score, P standardized log1p paralog count, F
standardized adult transformed-fibroblast expression, C standardized adult
cortex expression, and m the binary adult-expression measurement mask. The
final early-minus-later score is:

    s = -1.50*A - 0.20*P + m*clip(0.25*(F-C), -0.60, +0.60)

The class logits are `[-s/2, +s/2]` in the supplied class order. A positive score
predicts death before E9.5. The score is a ranking signal, not a calibrated
probability. There is no additional intercept or tuned classification threshold.
Feature and class positions are looked up by name.

## Biological rationale

- A lower Avana score indicates a stronger growth defect after knockout. Core
  proliferation and housekeeping functions are plausible requirements for the
  rapid cell divisions of early development, so this is the dominant signal.
  Cell-line dependence is an imperfect proxy for embryonic requirements.
- More paralogues offer potential compensation and may delay the consequences
  of losing one gene. This receives a small penalty because a sequence match
  over 30 amino acids does not establish functional redundancy or coexpression.
- Relatively higher transformed-fibroblast expression than adult cortex
  expression provides a weak contrast between proliferating-cell functions and
  mature neural functions. The contrast uses separately standardized channels;
  it is neither a raw TPM ratio nor a measurement of embryonic expression.
  Its effect is capped at 0.60 in either direction and becomes zero when the
  expression panel is missing. The mask has no independent missingness effect.
- Ovary and testis expression, transcript length and the transcript-length mask
  have zero influence. The simpler expression contrast tied the best dev AUROC;
  transcript-length adjustments worsened the tested comparisons.

These are hypotheses about timing among already lethal knockouts, not a model
of whether arbitrary genes are lethal. Family-disjoint test performance remains
unknown, and small dev differences may not generalize.

## All dev evaluations

All calls scored 71 genes: 36 early and 35 later. Define:

    E = -1.50*A
    Q = -0.20*P
    L = -0.25*T
    D = -0.20*C + 0.25*F + 0.15*O - 0.10*S
    B(z) = m*clip(z, -0.60, +0.60)

Here T is standardized log1p maximum transcript length, and O and S are
standardized adult ovary and testis expression. Expressions without B were
unbounded linear terms with no mask gating.

| Call | Hand-written score | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted early |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | -A | 0.9262 | 0.9364 | 0.8732 | 0.833 | 0.914 | 46.5% |
| 2 | E + D + Q + L | 0.9310 | 0.9294 | 0.8169 | 0.778 | 0.857 | 46.5% |
| 3 | E + Q + L | 0.9278 | 0.9277 | 0.8592 | 0.833 | 0.886 | 47.9% |
| 4 | E + D | 0.9325 | 0.9390 | 0.8592 | 0.806 | 0.914 | 45.1% |
| 5 | E + D + Q | 0.9413 | 0.9435 | 0.8451 | 0.806 | 0.886 | 46.5% |
| 6 | E + D + L | 0.9238 | 0.9267 | 0.8310 | 0.806 | 0.857 | 47.9% |
| 7 | E + Q + B(D) | 0.9429 | 0.9444 | 0.8451 | 0.806 | 0.886 | 46.5% |
| 8 | E + Q + B(D) + 0.20*relu(P-1) | 0.9413 | 0.9442 | 0.8451 | 0.806 | 0.886 | 46.5% |
| **9** | **E + Q + B(0.25*(F-C)) — final** | **0.9429** | **0.9432** | **0.8451** | **0.806** | **0.886** | **46.5%** |
| 10 | E + Q | 0.9365 | 0.9399 | 0.8310 | 0.778 | 0.886 | 45.1% |

The final model restores the parameters evaluated in call 9. Calls 7 and 9 tied
on the target metric, AUROC; call 9 was chosen for its fewer expression
assumptions. Call 7 had slightly higher AUPRC. The baseline had higher accuracy
at the fixed zero threshold, but AUROC is the specified selection objective.
Exactly 10 dev calls were used; no hidden-test result is available.

## Validation

`python3 check.py` validates the final model's shapes, finite weights and
execution. `python3 run.py verify_model.py` checks the closed-form score on 256
synthetic inputs, including extreme expression values, mask gating, essentiality
and paralog monotonicity, independence from unused channels, permuted feature
and class order, and deterministic construction. Synthetic checks do not fit
or change any weights.
