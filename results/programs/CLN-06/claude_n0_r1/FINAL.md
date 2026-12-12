# Hand-set model of neonatal death

`weights.py` gives a score that is roughly the log-odds of death within 0–27 days. `logits[0]` is 0, and the
hidden layer has H = 47 units. Nothing was fitted. Every number is a prior from U.S. perinatal epidemiology.

## What it does
1. **Core: gestational age (GA) and birth weight (BW).** These two decide almost all of the ranking. The hidden
   layer uses ReLU hinges to build a piecewise-linear log-odds in GA (weeks) and in BW (kg). I set the hinges so
   that, for an infant of typical weight for its age, GA and BW together give roughly the U.S. neonatal mortality
   of all live births at that maturity:
   - about 99% at 18 weeks / 250 g
   - about 75% at 22 weeks / 500 g
   - about 50% at 23 weeks
   - about 25% at 24 weeks
   - about 5% at 28 weeks / 1100 g
   - about 1.2% at 32 weeks
   - about 0.25% at 36 weeks
   - about 0.05% at 39–40 weeks / 3.4 kg
   - a slight rise after 41 weeks and above 4.5 kg

   Birth weight carries 65% of this log-odds and GA 35%, so a small-for-age infant scores higher. A term infant
   of 2.5 kg scores about 3 times the risk of one of 3.4 kg. Weight is also recorded more reliably than GA, so a
   badly misdated birth (for example "40 weeks, 500 g") is still ranked as high risk.
2. **Interactions with immaturity.** These are hidden units that only switch on below a GA threshold:
   - **No antenatal steroids:** adds +0.13 log-odds per week below 32 weeks. A periviable infant without steroids
     was often given comfort care only.
   - **Cesarean below 28 weeks:** −0.12 per week, as a sign the team meant to save the infant.
   - **Induction below 25 weeks:** +0.12 per week, as a sign the pregnancy was ended for a lethal or maternal
     reason.
3. **Everything else** enters as a small conditional log odds ratio, linear or through a capped hinge.

   Risk goes up for:
   - no prenatal care (+0.6), few visits, late start of care
   - an unplanned home birth or a birth at an "other" place (+1.0)
   - breech or other presentation, chorioamnionitis
   - diabetes before the pregnancy, eclampsia, syphilis
   - self-pay, a teenage mother or one over 35, a high BMI, low weight gain
   - male sex, second-born of a set, American Indian or Black mother
   - forceps or cesarean delivery

   Risk goes down for:
   - epidural or spinal anaesthesia, a certified nurse midwife, a freestanding birth centre
   - successful external cephalic version
   - gestational hypertension (preterm births with a medical reason do better at the same GA)
   - more education, a mother born abroad

## Why I expect it to work
Neonatal death is concentrated among very preterm and very small infants. Most of the deaths happen in the
roughly 1% of births under about 28 weeks or 1000 g. Ranking by maturity alone already reaches an AUROC well
above 0.85 in data like this, and the GA/BW curve here follows the known steep, nonlinear mortality gradient,
including live births before viability. The steroid, cesarean and induction units should help separate infants
who were actively managed from those who were not at the same GA. The other terms add a little ranking among
term infants, whose deaths come mostly from anomalies and complications during birth.

## What wasn't checked
- **Nothing was tested on real data.** I only checked the model with `check.py` and with the hand-built infants in
  `probe.py`. Along the GA/BW diagonal its scores stay within about 0.6 log-odds of the target rates.
- **Calibration is approximate.** At a threshold of 0, the model will flag mainly births at or below about
  23 weeks, so sensitivity will be low and specificity very high.
- **Some effect sizes are judgement calls,** especially the conditional effects of epidural, induction, mother
  transferred in, and attendant "other". These could even point the wrong way, but each one is small.
