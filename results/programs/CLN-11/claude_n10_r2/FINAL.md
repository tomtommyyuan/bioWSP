# NICU admission from antepartum variables — hand-set model

## What the model does
A small additive log-odds model (a linear part plus 7 ReLU "hinge" units in the hidden layer). Only the `nicu`
logit gets nonzero weights. None of the weights were fitted. Each comes from a published effect size, converted
into the standardized units. I worked out the per-unit scale of each input from the percentile table in TASK.md
(for example, the `RF_PDIAB` indicator runs from -0.11 to +9.37 z, so one unit is 9.48 z).

| Term | Form | Assumed effect |
|---|---|---|
| Pre-pregnancy diabetes | linear | OR ≈ 3.5 (log-OR 1.25 per indicator) |
| Pre-pregnancy hypertension | linear | OR ≈ 2.2 (log-OR 0.80) |
| Prior fetal deaths | linear | OR ≈ 1.6 per prior death |
| Prior other terminations | linear | OR ≈ 1.1 per termination |
| Missing BMI | linear | small +0.10 (a missing record is a mild sign of lower-quality care or reporting) |
| Maternal age | two hinges | U-shape: higher risk for young mothers (below ~23 y) and for ages above ~33 y; OR ≈ 1.4 at 40 y |
| BMI | three hinges | risk rises steadily above ~26 and faster in class II/III obesity; underweight (below ~19.5) is mildly raised |
| Prior live births | two hinges | nulliparity OR ≈ 1.2 compared with para 1; grand multiparity (4 or more) mildly raised |

The other missingness indicators are never set in training, so they get weight 0.

## Why I expect it to hold up
Every effect is a well-documented perinatal association. Their direction and rough size should be stable from year
to year, and none of them depends on quirks of the 2022 data. The 2024 test set should therefore score about the
same as dev. The ceiling is low because the outcome is mainly driven by intrapartum factors (preterm birth,
plurality, birthweight), and none of those are inputs. Antepartum maternal factors explain only a small part of NICU
admission, so an AUROC near 0.58 is about what these inputs can support.

## Dev results (2023, 35,702 births)
- Run 1 (final model): **AUROC 0.5792**
- Run 2 (diabetes OR raised to 4.5, hypertension to 2.5, overweight slope 0.20): AUROC 0.5782. That is slightly
  worse, so I reverted to the run-1 weights.

I used 2 of the 10 dev evaluations. The final `weights.py` has the run-1 values restored. `check.py` reports a
different file hash than in run 1, but the output on its synthetic inputs is identical (first logits [0, -0.758]).
