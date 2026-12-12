# Hand-written model of neonatal death (0–27 days)

`weights.py` uses one hidden layer with H = 64 ReLU units. Every number was set by hand. Nothing was fitted.
`logits[0]` is always 0. `logits[1]` (the score) is meant to be roughly the log-odds of neonatal death.

## What the model does
1. **Gestational age curve.** I wrote down approximate US neonatal mortality by completed week, as log-odds:
   about +3 at 20 weeks, −0.1 at 23, −1.8 at 25, −3.05 at 28, −4.95 at 34, −6.1 at 37, −7.1 at 40, then rising a
   little after 41 weeks. The model keeps 0.75 of this curve. It is built exactly from a linear term plus ReLU
   hinges at the knot weeks.
2. **Birth weight curve.** The same idea by grams: about +4 at 300 g, +1 at 500 g, −2.4 at 1000 g, −4.4 at 2000 g,
   −6.6 at 3000 g, −7.2 at 4000 g, with a small rise for very large infants. The model keeps 0.40 of it. The two
   shares add up to more than 1 because birth weight and gestational age are strongly correlated.
3. **Small for gestational age, 33–42 weeks.** Gestational age is recorded in whole weeks. For each week w there is
   a pair of ReLUs with a large gate: relu(T_w − BW + M(w − GA)) − relu(… − K). This is exactly
   clamp(T_w − BW, 0, K) when GA = w and 0 when GA > w. When GA < w it is the constant K, and the hinges of the
   gestational age curve are set to cancel that constant exactly. T_w is roughly the 10th percentile of birth
   weight for that week, and each gram below it adds 0.002 to the log-odds. Most neonatal deaths at term come from
   anomalies or growth restriction, and the additive curves alone underrate a very small infant born at term.
4. **Interactions at the limit of viability.** Each uses a 0/1 input as a gate on (26 − GA):
   - Steroids for lung maturation lower the score by 0.6 per week below 26 (flat below 22). They mark the decision
     to resuscitate actively.
   - Cesarean delivery lowers the score by 0.3 per week below 26 (flat below 22).
   - Maternal transfer lowers the score by 0.25 per week below 26 (transfer to a centre for active care).
   - Induction raises the score by 0.4 per week below 25 (comfort care, or termination for anomalies).
5. **Smaller terms**, all multiplied by 0.85. These are conditional log-odds ratios from the literature, made
   smaller because most of their effect already passes through gestational age and birth weight:
   - Raise the score: no prenatal care, few visits, diabetes before the pregnancy, chorioamnionitis, breech or other
     presentation, forceps, cesarean, maternal transfer, birth at home or elsewhere outside a planned setting, an
     "other" attendant, self-pay, male sex, a very young or older mother, obesity, syphilis, high parity, and a
     short interval since the last birth.
   - Lower the score: markers of normal managed labour (epidural, augmentation, induction at term, antibiotics),
     gestational hypertension or gestational diabetes at a given gestational age, a certified nurse midwife as
     attendant, and WIC.

## Why I expect it to work
Gestational age and birth weight carry most of the information. Ranking the many preterm deaths above the
survivors is mostly settled by them. Most of the AUROC that is left to gain is in the term and late-preterm births,
where the model relies on growth restriction, how and where the delivery happened, maternal transfer, presentation
and the mother's diseases. Pre-term birth in the US changes slowly from year to year, so the 2023 test cohort should
behave like the 2022 dev set.

## Dev results (200,000 births of the 2022 cohort, 755 neonatal deaths)
| run | change | AUROC | AUPRC |
|---|---|---|---|
| 1 | first model (GA 0.55, BW 0.55, covariates ×1.0, SGA 0.0012/g) | 0.9212 | 0.4510 |
| 2 | covariates ×1.5 | 0.9194 | 0.4376 |
| 3 | covariates ×0.7 | 0.9213 | 0.4565 |
| 4 | covariates ×0.85, GA 0.40 / BW 0.70 | 0.9199 | 0.4514 |
| 5 | GA 0.65 / BW 0.45 | 0.9220 | 0.4548 |
| 6 | GA 0.75 / BW 0.40 | 0.9223 | 0.4563 |
| 7 | SGA 0.0020/g (**final**) | **0.9224** | **0.4567** |

For the final model, counting score > 0 as a positive prediction: sensitivity 0.340, specificity 1.000, 0.16% of
births predicted to die.

Seven of the ten dev evaluations were used. Each change was one hand-chosen setting, not a search. After run 1 the
differences are about 0.001 AUROC, which is within the noise of a set with 755 deaths. The dev number may therefore
be slightly optimistic, and I expect the test AUROC to be about 0.92.

`probe.py` is a helper of mine. It prints model scores for made-up infants at chosen weeks and weights, to check
that the curves are what I intended. It never touches data.
