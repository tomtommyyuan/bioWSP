# Final model: hand-set NICU-admission risk score from antepartum variables

## What it does
`weights.py` builds a small additive log-odds model. Only the `nicu` logit is used; the `no_nicu` logit is 0.
All effects are hand-written as log-odds ratios per raw unit (years, BMI points, counts). They are converted to
standardized units using means and SDs that I worked out from the percentile table in TASK.md (for example,
age about 29.5 ± 5.9, BMI about 27.5 ± 6.4, diabetes 0→1 = +9.48 z, hypertension 0→1 = +5.97 z).

Linear terms:
- Pre-pregnancy diabetes: +1.30 log-odds (OR ~3.7). Pregestational diabetes brings prematurity, macrosomia,
  neonatal hypoglycaemia and respiratory distress.
- Pre-pregnancy (chronic) hypertension: +0.80 (OR ~2.2). It brings superimposed preeclampsia, growth restriction
  and iatrogenic preterm birth.
- Prior fetal deaths: +0.35 per death. Prior other terminations: +0.07 per termination.
- BMI missing: +0.30 (an unreported BMI goes with less complete records and less prenatal care).

Hinge units (a hidden layer of 7 ReLUs, each a one-sided bend at a knot):
- Maternal age: rises above 32 and rises more above 38 (more multiples and placental disease). It also rises
  below 23 (teen preterm births).
- BMI: rises above 25 (obesity), with a small rise below 19.5 (underweight).
- Parity: a first birth is slightly riskier than a second. Risk also rises from the third prior live birth on
  (grand multiparity).

No weight was fitted. Every number is a prior from the perinatal literature or clinical knowledge. I ran a few
coarse single-parameter checks on dev and kept a change only if it fit that prior knowledge.

## Why I expect it to hold in 2024
The effects are well-established epidemiological associations that are stable from year to year, and none uses
year-specific information. With no intrapartum data the signal is weak (most NICU admissions come from
unpredictable preterm births and delivery events), so a modest AUROC is expected.

## Dev results (2023, 35,702 births)
| version | AUROC |
|---|---|
| initial priors (missing BMI +0.10) | 0.5792 |
| **missing BMI +0.30 (final)** | **0.5802** |
| steeper older-age slopes | 0.5786 (reverted) |
| stronger diabetes (1.6) and hypertension (1.0) | 0.5801 (reverted, no gain) |
| stronger nulliparity effect (0.25) | 0.5799 (reverted) |

The final `weights.py` (sha256 9cf0d29820ad) scored dev AUROC **0.5802**. I used 5 of the 10 dev evaluations.
