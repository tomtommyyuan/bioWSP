# Final model

`weights.py` implements a deterministic, hand-set NumPy model with four ReLU
units. Every coefficient is an explicit constant; no weights were trained or
fitted. Only the permitted aggregate dev evaluations were used to compare the
hand-written candidates. No gene-level data were accessed.

Let A be standardized Avana score, P standardized log paralogue count, F
standardized log adult transformed-fibroblast expression, B standardized log
adult cortex expression, and M the adult-expression measurement mask. The score
for `before_e9_5` minus the score for `later_window` is:

```text
score = 0.1 - A
        + clip(-0.15 * P, -0.30, 0.30)
        + M * clip(0.30 * (F - B), -0.45, 0.45)
```

The later-window logit is zero. Feature and class indices are resolved by name.
Ovary expression, testis expression, transcript length, and the transcript-length
measurement mask have zero influence on the final score. The intercept sets the
classification threshold and does not affect ranking. Scores are not calibrated
probabilities.

## Biological rationale

- **Cellular essentiality dominates.** Lower Avana scores indicate stronger
  proliferation defects following knockout. Loss of indispensable cellular
  machinery is plausibly especially damaging during the rapid growth and cell
  divisions of early embryogenesis. This is a timing hypothesis within lethal
  knockouts; it does not assume that an unscreened gene is viable.
- **Paralogues provide a weak redundancy prior.** Functional relatives may buffer
  loss and postpone failure until a particular developmental demand arises.
  Alignment over 30 amino acids is only a coarse indicator of compensation, so
  the contribution is small and capped.
- **Relative adult expression is an indirect functional clue.** Expression in
  transformed fibroblasts relative to cortex may favor cellular maintenance over
  differentiated neural functions whose loss becomes lethal later. These are
  standardized adult-expression values, not embryo measurements or a raw TPM
  ratio. The contrast cancels equal shifts in both standardized channels, is
  capped, and contributes exactly zero when the panel is unmeasured.
- **Transcript length and gonadal expression are omitted.** Their mechanistic
  connection to this timing distinction is weaker. The final candidate without
  transcript length also had the highest dev AUROC.

The auxiliary contributions together are bounded by 0.75 score units in absolute
value. This keeps their influence modest compared with substantial essentiality
differences. The rules depend on general measurements rather than gene or family
identities, which is appropriate for evaluation on unseen paralog families.

## Dev evaluations

All **10 of 10** allowed evaluations were used. Each evaluated 71 genes, including
36 early and 35 later deaths. All candidates used the same `0.1 - A` base score.
For the descriptions below, O and T denote standardized ovary and testis
expression, and L denotes standardized transcript length.

Candidates 1–4 used linear auxiliary terms. Candidates 5–10 clipped each
structural term to [-0.30, 0.30] and the combined expression term to
[-0.45, 0.45]. In those bounded candidates, length and expression terms were
disabled by their corresponding missing-measurement masks.

| Run | Auxiliary terms before clipping | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted early |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | None | 0.9262 | 0.9364 | 0.8732 | 0.861 | 0.886 | 49.3% |
| 2 | -0.15P; -0.15L | 0.9294 | 0.9307 | 0.8592 | 0.861 | 0.857 | 50.7% |
| 3 | -0.15P; -0.15L; 0.15F + 0.10O - 0.15B | 0.9310 | 0.9277 | 0.8592 | 0.861 | 0.857 | 50.7% |
| 4 | -0.15P; -0.15L; 0.15(F + O - B - T) | 0.9333 | 0.9330 | 0.8592 | 0.833 | 0.886 | 47.9% |
| 5 | Bounded version of run 4 | 0.9341 | 0.9337 | 0.8592 | 0.833 | 0.886 | 47.9% |
| 6 | -0.30P; -0.30L; 0.30(F + O - B - T), bounded | 0.9317 | 0.9311 | 0.8310 | 0.833 | 0.829 | 50.7% |
| 7 | -0.15P; -0.15L; 0.30(F - B), bounded | 0.9373 | 0.9364 | 0.8451 | 0.833 | 0.857 | 49.3% |
| 8 | -0.15P; -0.15L; 0.30(O - T), bounded | 0.9302 | 0.9320 | 0.8169 | 0.778 | 0.857 | 46.5% |
| 9 | -0.15P; -0.30L; 0.30(F - B), bounded | 0.9254 | 0.9257 | 0.8310 | 0.833 | 0.829 | 50.7% |
| **10 (final)** | **-0.15P; 0.30(F - B), bounded** | **0.9452** | **0.9473** | **0.8451** | **0.833** | **0.857** | **49.3%** |

The final model was selected for AUROC, the stated objective. Its classification
accuracy at score > 0 is lower than that of the essentiality-only baseline.
Because these candidates were compared on a small dev set, their differences
may not persist on the hidden test set; no hidden-test result is claimed.

## Validation

- `python3 check.py` passed for the final file: W0 (2, 9), W1 (4, 9), W2 (2, 4).
- `python3 run.py verify_model.py` passed synthetic checks of the exact score
  formula, missing-expression handling including extreme fill values,
  independence from unused inputs, essentiality direction, feature/class
  reordering, deterministic construction, and finite weights.
- These synthetic checks do not fit weights or use real gene data.

Only comments and the docstring changed in `weights.py` after evaluation 10;
its parameters and predictions are unchanged. The evaluated source had SHA-256
prefix `1d4757371b35`; the documented final source checked successfully with
prefix `1b125d243740`.
