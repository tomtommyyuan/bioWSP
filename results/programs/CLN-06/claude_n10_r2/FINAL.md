# Hand-written model of neonatal death

`weights.py` builds a model with one hidden layer of 49 ReLU units. No weights were fitted: every number is a
prior from perinatal epidemiology. The score is on a log-odds scale.

## What it does
1. **Gestational age curve f(GA).** A piecewise-linear log-odds of neonatal death by completed weeks. It runs from
   about +3 at 20 weeks or less, through about 0 at 23 weeks, -3.2 at 28, -4.5 at 32 and -6.6 at 37, to about -7.5
   at 39–40 weeks, then rises a little after 41 weeks. This follows the shape of the US gestational-age-specific
   rates. Each knot is one hidden unit `relu(GA - k)`.
2. **Birth weight curve g(BW).** The same kind of curve by birth weight: about +3 at 300 g, 0 near 550 g, -2.5 at
   1000 g, -4.5 at 2000 g and -6.9 at 3000 g. It is flattest around 3500–4000 g and rises a little for macrosomia.
3. **Combined score:** `0.6·f(GA) + 0.55·g(BW)`. The two curves are strongly correlated, so each gets about half
   its own weight. When they disagree the average is a reasonable result: a small baby for its gestational age
   gets a higher score than its GA alone gives, and a very low weight recorded at "term" (probably an error in the
   GA) still gets a high score.
4. **Very preterm birth × active management.** Before 28 weeks, steroids for lung maturation and a cesarean
   delivery signal that the team planned to resuscitate, which lowers the risk more the earlier the birth.
   Induction at these ages points the other way (often comfort care or termination), which raises it. Each is one
   unit `b·relu(28 − GA)`, built as `relu(28 − GA − 40(1 − b))`.
5. **Small adjustments, given GA and BW (log-odds):**
   - Higher: male sex; non-Hispanic Black or American Indian mother; no prenatal care; few visits; a pregestational
     diabetes; chronic hypertension; eclampsia; syphilis and other infections; chorioamnionitis.
   - Higher: breech or other presentation; forceps; cesarean, especially after a trial of labour; transfer of the
     mother; a birth outside a hospital (unplanned or unknown home birth highest) or with an "other" attendant;
     self-pay or Medicaid.
   - Higher: a teenage or older mother; obesity; smoking (capped, so the code 98 can't take over); a short interval
     since the last birth; earlier losses; first or high-order births; twins or a later-born infant of a set.
   - Lower: gestational diabetes and gestational hypertension (closely monitored, often delivered on purpose);
     WIC; more education; mother born abroad; epidural; antibiotics in labour.
6. **Intercept.** Set so that a typical term birth scores about -7.6 (around 0.05%). This only changes the
   score > 0 statistics, not the ranking.

## Why I expect it to work
Gestational age and birth weight explain most of neonatal mortality. Risk falls by orders of magnitude from 22 to
39 weeks and from 500 g to 3000 g, and the hidden layer models that curve directly, with no need for scaling. The
other factors mostly sort the term and near-term births, where about a third of the deaths happen. Those effects
are small and their signs are well known. Every feature is fixed at delivery and the rules don't depend on the
year, so the model should carry over to the 2023 cohort.

## Dev results (200,000 births of the 2022 cohort, 755 deaths)
| variant | AUROC | AUPRC |
|---|---|---|
| A_GA 0.55, A_BW 0.6 | 0.9227 | 0.4637 |
| A_GA 0.4, A_BW 0.75 | 0.9215 | 0.4623 |
| A_GA 0.7, A_BW 0.45 | 0.9229 | 0.4638 |
| A_GA 0.6, A_BW 0.55, other terms ×1.5 | 0.9224 | 0.4540 |
| A_GA 0.6, A_BW 0.55, other terms ×0.7 | 0.9222 | 0.4669 |
| **final: A_GA 0.6, A_BW 0.55, other terms ×1.0** | **0.9229** | **0.4639** |

Final model at score > 0: sensitivity 0.457, specificity 0.999, 0.29% of births predicted to die.

I made only these few coarse checks on dev. The differences between them (about 0.001 AUROC) are within the noise
of 755 deaths, so I didn't tune further.
