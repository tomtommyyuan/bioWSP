# Hand-set NICU-admission model (antepartum inputs only)

## What it does
`weights.py` builds an additive log-odds model, with the NICU score written in raw clinical units. Every
weight is a log-odds ratio I chose from published perinatal epidemiology. Nothing was fitted.

- **Unscaling:** I worked out approximate 2022 means and SDs from the medians and percentiles in TASK.md. For
  example, age has mean ≈29.5 and SD ≈5.75, and the 1.2% diabetes prevalence gives SD ≈0.109. Each weight is
  then a log-OR per raw unit times the SD. I also convert the hinge knots (age 35, BMI 25 and so on) to
  standardized units this way.
- **Linear terms:** pre-pregnancy diabetes +1.05 (OR ≈2.8: hypoglycaemia, macrosomia, preterm birth, anomalies),
  chronic hypertension +0.75 (OR ≈2.1: superimposed preeclampsia, growth restriction, medically indicated
  preterm delivery), +0.30 per prior fetal death, and missing BMI +0.10 (a sign of weaker prenatal care or
  record completion).
- **Hidden layer:** 11 ReLU hinges, which give piecewise-linear non-linear effects:
  - Maternal age is U-shaped. Risk rises below 21 and above 35, more steeply above 40, which partly reflects
    IVF multiples.
  - BMI risk rises from 25 and more steeply from 35. A small rise for underweight (BMI below 18.5) reflects
    growth restriction and preterm birth.
  - Parity is U-shaped: +0.15 for a first birth and +0.06 per prior live birth beyond 3.
  - Prior terminations or losses add +0.08 each, and the effect stops growing after 3. Prior fetal deaths stop
    adding after 2.

When an input is missing, the field holds the median, so it adds nothing and only its missingness flag
counts. Only the BMI flag varies in this data.

Effects relative to a typical 30-year-old para-1 mother with BMI 26, from `probe.py`:
diabetes +1.05, hypertension +0.75, age 44 +0.55, BMI 45 +0.44, one prior fetal death +0.30, age 16 +0.23,
nulliparity +0.15, age 38 +0.14.

## Why I expect it to work
- The ranking follows well-established risk factors with the right sign and plausible relative sizes. The two
  pre-pregnancy medical conditions dominate, then extreme age and BMI, then obstetric history.
- The model is additive, monotone where it should be, and has few degrees of freedom. Since nothing was fitted
  to 2022, there is nothing to overfit, and these relationships are stable from year to year, so it should
  carry over to 2024.
- Only the ranking matters, so moderate errors in the absolute effect sizes cost little AUROC.

## Expected performance
No score was available before the hidden test, so I can't give a measured number. My guess is a test AUROC of
roughly 0.57–0.62. The inputs leave out gestational age, plurality and delivery events, which drive most NICU
admissions, so the achievable discrimination is limited.
