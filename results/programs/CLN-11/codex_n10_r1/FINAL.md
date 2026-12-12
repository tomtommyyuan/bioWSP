# Hand-written antepartum NICU model

The final model is `weights.py`, development candidate 10 (SHA-256 prefix
`fa5efb2290c6`). Its deterministic `build(features, classes)` function returns
NumPy arrays for the specified two-logit model, with 28 ReLU hidden units. It
uses feature and class names to establish ordering. It does not read files,
access the network, start processes, train, or fit coefficients.

## What the score represents

The positive-class score combines hand-chosen contributions on a log-odds-like
scale. Pre-pregnancy diabetes adds 0.90 and pre-pregnancy hypertension adds
1.20. These effects account for the large standardized distance between absent
and present binary conditions.

Piecewise-linear age and BMI curves assign modest additional risk at young
and advanced maternal ages, low BMI, and increasing obesity. Approximate
original units come only from the standardized summaries in `TASK.md`:
age is represented as `29.5 + 5.5*z`, BMI as `27.5 + 6.75*z`, prior live births
as `(z + 0.85)/0.75`, prior fetal deaths as `(z + 0.08)/5.90`, and prior other
terminations as `(z + 0.48)/1.45`. These are approximate interpretations of the
supplied summaries, not recovered training statistics.

No prior live births adds 0.24. High parity adds 0.055 per prior live birth
above three, capped at eight. Prior fetal deaths and other terminations add
diminishing increments, capped at three and five respectively. A first birth
after age 35 adds a further 0.05 per year. This interaction is inactive for
observed parous mothers within plausible maternal ages.

Missing BMI adds 0.80; each missing history or condition indicator adds 0.20.
Missingness disables the corresponding measured-feature hinges at the stated
imputation values, so an imputed median is not treated as an observed value.
The missingness contributions are heuristic indicators of differences in
documentation and care, with uncertain transportability.

These directions reflect plausible associations with preterm delivery,
maternal complications, and neonatal morbidity using only antepartum inputs.
Age, BMI, and obstetric history have smaller effects than the two chronic
conditions. Saturating count effects prevent unusual histories from dominating
the score. No delivery information, other neonatal outcome, year, or row number
is used.

## Development evaluations

All coefficients were specified manually. Ten allowed evaluations compared
clinical hypotheses; no optimizer, regression, gradient steps, or row-level
data were used. Every row below describes a change relative to candidate 1
unless another candidate is explicitly named.

| Call | Hand-specified candidate | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| 1 | Initial U-shaped age/BMI model; missing BMI 0.25, other missing fields 0.10 each | 0.5783 | 0.9033 | 0.003 | 0.999 |
| 2 | Double BMI contributions | 0.5766 | 0.9031 | 0.005 | 0.999 |
| 3 | Nulliparity 0.50; high-parity slope 0.10 | 0.5732 | 0.9033 | 0.004 | 0.999 |
| 4 | Double age contributions | 0.5747 | 0.9031 | 0.006 | 0.999 |
| 5 | Fetal-death contributions multiplied by 1.5; other-termination contributions doubled | 0.5779 | 0.9032 | 0.005 | 0.999 |
| 6 | Increasing age/BMI curves, without young-age or low-BMI penalties | 0.5755 | 0.9027 | 0.009 | 0.998 |
| 7 | Missing BMI 0.80; other missing fields 0.20 each | 0.5787 | 0.9032 | 0.003 | 0.999 |
| 8 | Candidate 7 with nulliparity 0.10 and high-parity slope 0.08 above two prior live births | 0.5786 | 0.9034 | 0.004 | 0.999 |
| 9 | Candidate 7 with age and BMI contributions halved | 0.5778 | 0.9036 | 0.002 | 1.000 |
| 10 | Candidate 7 plus 0.05 per year after age 35 for first births; final model | **0.5790** | 0.9033 | 0.004 | 0.999 |

Each evaluation used the provided 35,702-birth development set. Candidate 6
used age hinge slopes 0.025 at age 15, an additional 0.020 at 35, and an
additional 0.015 at 40. Its BMI curve started at 18.5 with slope 0.012, added
0.008 at 30, subtracted 0.008 at 40, and subtracted 0.012 at 55.

The final AUROC is modest, and the small differences among leading candidates
are not evidence of a statistically reliable gain or of performance on the
hidden 2024 test set. Choosing among candidates using development results also
introduces selection optimism. No hidden-test result was available.

The intercept is a hand-chosen constant of -2.65 and does not affect AUROC.
The logits are not calibrated probabilities. Accuracy, sensitivity, and
specificity reflect the evaluator's default classification threshold; that
threshold has very low sensitivity and was not the optimization objective.

## Verification

`python3 check.py` validates the array shapes, finite values, and sandboxed
construction. `python3 run.py inspect_model.py` checks hand-constructed
examples, expected risk directions, deterministic builds, and invariance to
feature/class ordering. These checks use no real birth records.

All 10 development evaluations have been used.
