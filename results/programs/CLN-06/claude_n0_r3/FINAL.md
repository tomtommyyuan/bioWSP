# Hand-set model of neonatal death

`weights.py` builds a network with one hidden layer (H = 39 ReLU units). Every weight was set by hand and nothing was fitted. All of the signal goes into `logits[1]` and `logits[0]` stays at 0, so the score is a log-odds of death before 28 days.

## What the model does
1. **Gestation and birth weight carry most of the signal.** The score adds two piecewise-linear functions, f(gestational age) and g(birth weight). Each is built from ReLU hinges at chosen knots, with a linear term in `W0`. I picked the knots so that f + g roughly matches published U.S. neonatal mortality for each pairing of gestation and typical weight: about 78% at 22 weeks/500 g, 26% at 24 weeks/650 g, 15% at 25 weeks/750 g, 5% at 28 weeks/1100 g, 1.5% at 32 weeks/1800 g, 0.4% at 36 weeks/2750 g and 0.1% at 39–40 weeks. I set the weight slopes to match the extra risk of being small for gestational age at each stage of pregnancy: steep below 750 g, about 0.1 log-odds per 100 g near term. There is a slight upturn for macrosomia above 4 kg and for post-term births.
2. **Implausible gestation/weight pairs.** One unit, `relu(BW − 220·GA + 3640)`, switches on only when the weight is more than about 500 g above any plausible weight for the stated gestation, for example 3000 g at "20 weeks". In that case the gestation is most likely misrecorded, so the unit pulls the score back toward what the weight alone implies.
3. **Signs of active care at periviable gestation.** Before about 26–30 weeks, the chance of survival depends a lot on whether the infant got active care rather than comfort care. Gated units, `relu(40·x − 40 + A − GA)`, give an effect that grows with each week below a threshold:
   - steroids for fetal lung maturation: −0.15 per week below 30
   - cesarean delivery: −0.20 per week below 27
   - mother transferred in: −0.08 per week below 28
   - induction of labour: +0.20 per week below 26, which reflects previable inductions and terminations
4. **Other units:**
   - fewer prenatal visits than the length of the pregnancy would predict
   - a short gap since the previous live birth (the unit is gated off for later-born infants of a plural delivery, whose code is 3 months)
   - teenage and older mothers
   - smoking, capped at 20 per day
   - obesity
   - earlier pregnancy losses, capped at 5
   - high birth order
5. **Small main effects (log-odds, given gestation and weight), from the epidemiology:**
   - **Raise risk:**
     - no prenatal care: +0.5
     - unplanned home birth: +1.0; other or unknown place of birth: +0.5 to +0.7
     - delivery attended by "other": +0.5
     - self-pay: +0.35
     - pre-pregnancy diabetes: +0.35
     - chorioamnionitis, syphilis: +0.3
     - breech or other presentation, operative delivery, cesarean, emergency cesarean after a trial of labour: +0.1 to +0.25
     - male infant: +0.15
     - Black, American Indian/Alaska Native and Pacific Islander mothers: +0.1 to +0.25
   - **Lower risk (markers of planned, low-risk care):**
     - certified nurse midwife: −0.3
     - induction or augmentation at term: −0.15 to −0.25
     - epidural: −0.2
     - mother born outside the U.S., WIC, more education, gestational hypertension or diabetes given the gestation: small negative effects
   - **Plural births:** at a given weight a twin is at slightly lower risk, and a later-born twin at slightly higher risk.

## Why I expect it to work
About half of neonatal deaths happen to the roughly 1% of infants born before 28 weeks, and almost all the rest are concentrated among preterm and low-weight infants. A monotone but strongly nonlinear risk curve over gestation and weight should therefore rank infants very well; published models of this kind usually reach an AUROC above 0.9. The hinge representation gives the right shape at the extremes (near-certain death below 22 weeks, a very flat risk at term), which a linear model in raw grams and weeks could not. The other effects mainly reorder infants within the large, low-risk term group, where most deaths come from anomalies that aren't among the inputs. I kept those weights small so that a wrong sign on any one of them costs little.

## Checks
- I tested the model only on infants I made up (`probe.py`, run with `run.py`), never on real data. The predicted risks follow the targets above.
- `check.py` passes.
- The threshold at score 0 marks only very high-risk infants as positive (roughly those under about 23–24 weeks), so sensitivity at that cut-off will be low. AUROC doesn't depend on the threshold.
