# Hand-set neonatal death model

`weights.py` builds a model with one hidden layer of 47 ReLU units. I set every weight myself from published
U.S. perinatal epidemiology. Nothing was fitted. The score is meant to read roughly as the log-odds of death
before 28 days. A typical term birth scores about -7.2 (≈0.07%), and a 22-week, 500 g birth scores about +1
(≈70%).

## Structure
1. **Gestational age and birth weight carry most of the signal.** Each one goes through a piecewise-linear curve
   (hinge units at 17 gestational-age knots and 19 birth-weight knots). The curves follow the approximate U.S.
   neonatal mortality for each week and each weight band: from about 95% below 21 weeks or 400 g, through about
   25% at 24 weeks or 650 g and about 5% at 28 weeks or 1100 g, down to about 0.06% at 39–41 weeks or 3.5–4 kg.
   Both curves rise again for post-term and macrosomic infants. The two curves are averaged with weight 0.5
   each. The two measures are strongly correlated, so a birth where they agree keeps the full risk range, while a
   discordant birth falls in between. For example, a severely growth-restricted infant at a given week gets a
   higher score than an appropriately grown one.
2. **Discordance corrections.** These use linear functions of weight minus the median weight expected for the week
   (E ≈ 3400 + 190·(GA − 39) g):
   - If the weight is more than 1.5 kg above E, the gestational age is probably misrecorded, so the score
     follows the weight. This correction is capped.
   - If the weight is more than 1.5 kg below E, the measured weight gets more trust.
3. **Interactions with prematurity**, built as gated hinge units:
   - Antenatal steroids are protective, and more so the further below 34 weeks. They also mark active
     rather than comfort care at periviable gestations.
   - A cesarean is slightly harmful at term but protective below 30 weeks.
   - Induction is favourable at term but harmful below 26 weeks, where it often means delivery with comfort
     care.
4. **Small additive adjustments**, mostly 0.05–0.5 on the logit scale. They cover:
   - **Infant:** male sex. Twins get a small negative term because twin weight is naturally low for the week;
     later-born infants of a multiple delivery get a small positive term.
   - **Mother:** teenage or older mother; maternal race and ethnicity (small terms); born outside the U.S.
     (protective); education; short stature; obesity; earlier losses; short birth interval.
   - **Care and payment:** no or few prenatal visits; late start of care; self-pay or Medicaid; WIC; smoking
     (capped).
   - **Pregnancy conditions:** pre-existing diabetes or hypertension; eclampsia; chorioamnionitis; syphilis and
     hepatitis C.
   - **Presentation and delivery:** breech or other presentation; operative vaginal delivery; cesarean after a
     trial of labour.
   - **Markers of planned, attended labour (lower risk):** epidural, augmentation, a certified nurse midwife
     attending.
   - **Unplanned or unattended births (higher risk):** home birth that was not intended or whose intent is
     unknown, births in other places, an "other" attendant, and the mother transferred in.

## Why I expect it to work
Most neonatal deaths in U.S. birth cohorts are infants born extremely preterm or extremely small, and many are
born before 24 weeks. Gestational age and birth weight alone usually reach an AUROC around 0.85–0.9 on these
files. The model ranks that group at the top with a monotone, steep curve, and the other inputs only reorder
infants at similar gestational age and weight. The main deaths it cannot see are term infants who die of
congenital anomalies, because anomalies are not among the inputs. The few inputs that hint at them (transfer of
the mother, abnormal presentation, pre-existing diabetes) get modest positive weights.

Because the score is roughly calibrated, very few infants have a score above 0, almost all of them below about
23 weeks or 550 g. Sensitivity at that threshold will therefore be low and specificity close to 1. AUROC does
not depend on the threshold.

`probe.py` (run with `python3 run.py probe.py`) prints the score on hand-made births across the gestational age
and birth weight range as a check.
