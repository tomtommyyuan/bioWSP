# Hand-set model of neonatal death

## What the model does
The score is an approximate log-odds of death before 28 days (`logit[0]` is 0, so all of it sits in
`logit[1]`). Every weight is set by hand in `weights.py`. None was fitted.

1. **Maturity curves (the main signal).** The hidden layer has 34 hinge units, `relu(knot - x)`. They build two
   piecewise-linear curves, both flat outside their knots:
   - `g(GA)`: log-odds of neonatal death by completed weeks of gestation, from rough U.S. figures I remember
     (≈90% below 21 weeks, ≈70% at 22, ≈45% at 23, ≈23% at 24, ≈4% at 28, ≈1% at 32, ≈0.2% at 37 and ≈0.06% at
     39–40, rising a little after 41).
   - `h(BW)`: log-odds by birth weight (≈85% under 500 g, ≈35% at 500–749 g, ≈10% at 750–999 g, ≈1% at
     1500–1999 g, ≈0.1% at 2500–2999 g, lowest around 3.5–4.25 kg, rising again for macrosomia).

   The score uses `0.45·g + 0.55·h`. An infant of the expected weight for its gestation gets the curve value.
   An infant small for its gestation gets more risk than its gestation alone gives. A very short recorded
   gestation with a term-size weight (probably a recording error) is pulled toward low risk.
2. **Gated units for the limit of viability.** These are units of the form `relu(25·flag − 25 + knot − GA)`,
   which are non-zero only when the flag is set and the gestation is short:
   - **Cesarean** before 26 weeks lowers the risk by 0.4 log-odds per week below 26.
   - **Antenatal steroids** before 29 weeks lower it by 0.2 per week.
   - **Induction** before 24 weeks raises it.

   At 22–24 weeks a cesarean or steroids mark that the team chose active intensive care. A vaginal birth without
   steroids often means comfort care or a termination.
3. **Smaller terms.** Two hinge units make the mother's age U-shaped (young teens; about 40 or older), and two
   make cigarettes count with a cap at 20 a day. The other inputs have linear weights, set as log odds ratios
   that hold *given* gestation and weight:
   - **Raise risk:** no prenatal care (+0.5); mother transferred in for maternal or fetal reasons (+0.5); an
     unplanned or out-of-hospital birth (home not intended +1.0, other place +0.6); attendant "other" (+0.4);
     diabetes before pregnancy (+0.4); chorioamnionitis (+0.3); syphilis (+0.3); self-pay (+0.3); non-cephalic
     presentation; forceps or cesarean; male sex (+0.25); American Indian or Alaska Native mother.
   - **Lower risk:** gestational hypertension and gestational diabetes (once gestation is known, these mark
     planned deliveries); epidural; induction at term; WIC; mother born outside the U.S.; more education and
     more prenatal visits.

## Why I expect it to work
Gestation and birth weight explain most of the variation in neonatal death. Deaths cluster heavily among
extremely preterm, extremely small infants, so a good monotone curve on those two inputs gives most of the
AUROC. The other terms are kept small. The adjustments are effects that hold within a given gestation and
weight; the crude associations are mostly already carried by maturity, so smaller weights avoid counting the
same risk twice. Nothing comes from the data, so the model should carry over to the 2023 cohort about as well
as to 2022.

## Dev results (200,000 births of the 2022 cohort, 755 deaths)
| run | change | AUROC | AUPRC |
|---|---|---|---|
| 1 | first model (GA 0.45 / BW 0.55) | 0.9227 | 0.4564 |
| 2 | all linear adjustments ×1.5 | 0.9211 | 0.4467 |
| 3 | GA 0.30 / BW 0.70 | 0.9217 | 0.4550 |
| 4 | GA 0.60 / BW 0.40 | 0.9222 | 0.4566 |
| 5 | **final** = first model (GA 0.45 / BW 0.55, adjustments ×1) | **0.9227** | **0.4564** |

With score > 0 counted as predicting death, the final model has sensitivity 0.334 and specificity 1.000, and
it predicts death for 0.16% of births. The four variants differed by less than 0.002 in AUROC, which is within
noise for 755 deaths. I kept the original hand-set values and did no further tuning on dev. I used 5 of the 10
dev evaluations.
