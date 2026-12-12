# Hand-set NICU admission model (antepartum variables only)

## What it does
The score is an additive log-odds of NICU admission, with every coefficient set by hand from published perinatal
epidemiology. Nothing was fitted. Only the `nicu` logit row is non-zero, so score = that logit. Each coefficient is
written per **raw** unit (years, kg/m², counts). It is converted to the standardized inputs with means and SDs that
I worked out by hand from the percentile table in TASK.md. For example, age has mean 29.5 and SD 5.8 because a
median of 30 gives +0.09 and a 1st percentile of 18 gives -1.99. Diabetes prevalence comes out at about 1.1% and
hypertension at about 2.9%.

- **Linear terms (log-odds per unit):**
  - pre-pregnancy diabetes: +1.20 (odds ratio about 3)
  - chronic hypertension: +0.70 (odds ratio about 2)
  - prior fetal deaths: +0.45 each
  - prior other terminations: +0.07 each
  - missing BMI: +0.05
- **Hidden layer:** 9 ReLU hinge units, which model the non-linear (U-shaped) risks:
  - BMI: +0.025 per unit above 25, plus +0.010 per unit above 40, and +0.05 per unit below 18.5.
  - Maternal age: +0.03 per year below 25, +0.035 per year above 32, and a further +0.04 per year above 40.
  - Parity: +0.20 for a first birth (nulliparity) and +0.08 per prior live birth beyond 2.
  - Prior fetal deaths: the effect flattens after the first one (-0.20 per death beyond 1).
- **Intercept:** -2.3, which matches the base rate of about 9%. It does not affect AUROC.

## Why I expect it to work
- **Pregestational diabetes and chronic hypertension** are the strongest pre-labour predictors of NICU admission.
  They bring fetal macrosomia, hypoglycaemia, preeclampsia, growth restriction and iatrogenic preterm delivery. So
  they carry the largest weights.
- **Obesity, both ends of the maternal age range, nulliparity, grand multiparity and a history of fetal loss** are
  each well-documented moderate risk factors. They act mainly through preterm birth, hypertensive disorders,
  gestational diabetes and caesarean delivery. Hinges give each of them a monotone or U-shaped effect with no
  extreme extrapolation.
- **Coefficient sizes** are modest and close to typical published adjusted odds ratios. Only the ranking matters,
  so the relative order of the weights (diabetes > hypertension > prior fetal death > extreme BMI or age > parity)
  is what counts.
- **Holding up in a later year:** these relationships are biological and stable from year to year. Nothing depends
  on artefacts of the 2022 data, so the model should generalise to the 2024 births.

## Checks
- `python3 check.py` passes.
- `probe.py` prints predicted risks for constructed raw profiles, and they look sensible:
  - baseline: 9.4%
  - pre-pregnancy diabetes: 25.6%
  - chronic hypertension: 17.3%
  - age 42: 13.8%
  - BMI 45: 14.8%
