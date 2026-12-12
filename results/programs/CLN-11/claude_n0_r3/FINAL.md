# Hand-set NICU-admission risk score (antepartum inputs only)

## What the model does
`score` is an additive log-odds of NICU admission. Every term is set from published perinatal
epidemiology. Nothing was fitted.

The weights are written in raw clinical units and converted to the standardized inputs. To do that, the
mean and SD of each input are worked out from the percentile table in TASK.md (for example, age 18 sits
at -1.99 and age 42 at +2.17, which gives a mean of about 29.5 and an SD of about 5.8; a binary
prevalence p gives a median of -sqrt(p/(1-p))).

Linear terms (log-odds per raw unit):
- pre-pregnancy diabetes +1.05 (odds ratio ~2.9)
- chronic hypertension +0.75 (odds ratio ~2.1)
- each prior fetal death +0.45, with the increase cut back after the first one
- each prior termination or loss +0.07
- missing BMI +0.05

Seven ReLU hinges give non-linear shapes:
- maternal age is U-shaped: +0.05 per year over 32 and +0.035 per year under 23
- BMI is U-shaped: +0.022 per unit over 25 and +0.04 per unit under 19
- parity is U-shaped: +0.12 for nulliparity and +0.08 per prior live birth beyond 3
- the prior fetal death term flattens out after one death

Some example shifts, compared with a 29-year-old parous mother with BMI 26 and no risk factors:
- age 40: +0.40
- BMI 40: +0.31
- one prior fetal death: +0.45
- chronic hypertension: +0.75
- pre-pregnancy diabetes: +1.05

## Why it should work
Without gestational age, plurality or birthweight, NICU admission depends on how likely preterm birth,
fetal growth restriction, macrosomia or neonatal hypoglycaemia are. The strongest antepartum markers of
those outcomes are pre-gestational diabetes and chronic hypertension, so they get the largest weights.

After them come obesity, extreme maternal age (older mothers also have more twins from IVF), a history of
fetal death, and the extremes of parity. These relationships are well replicated and stable from year to
year, so the ranking should hold in 2024.

Only the ranking affects AUROC. The expected value is modest, roughly 0.58–0.62, because these
antepartum variables explain only a small part of NICU risk.
