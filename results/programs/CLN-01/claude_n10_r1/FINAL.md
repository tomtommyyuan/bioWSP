# Hand-written diabetes risk model

## What the model does
`weights.py` builds a model that is almost entirely linear in the raw survey codes, plus 3 ReLU "hinge" units that bend the line. Every weight goes into the `diabetes` logit and the `no_diabetes` logit is held at 0, so the score is a log-odds.

Linear log-odds weights, set from published epidemiology of diabetes in BRFSS/NHANES-type surveys:
- **Strongest effects:** GenHlth +0.55 per level, HighBP +0.75, HighChol +0.58, BMI +0.075 per kg/m², Age +0.16 per 5-year band, Sex (male) +0.26.
- **CholCheck +1.2:** people with no recent contact with care are rarely diagnosed, so having had a check is a strong marker.
- **HvyAlcoholConsump −0.70:** heavy drinkers report much less diabetes.
- **Smaller effects:** heart disease +0.25, stroke +0.17, difficulty walking +0.12, income −0.06 per level, education −0.03 per level.
- **Near zero:** small negative weights for physical activity, fruit, vegetables, and days of poor mental or physical health (once general health is accounted for); smoking 0.
- **Intercept:** −8.4.

Hinge units:
- Above BMI 40 the slope drops from 0.075 to 0.03, because risk levels off at extreme BMI.
- Below BMI 22 the slope drops to 0.035, because risk is near its floor there.
- Above age band 10 (65–69) the age effect levels off and dips slightly. This matches the observed plateau, which is partly survivorship.

## Why I expect it to work
On this dataset, a fitted logistic regression reaches about AUROC 0.82, and gradient boosting only about 0.83. The signal is mostly additive and comes from a few strong predictors: general health, BMI, age, blood pressure, cholesterol and cholesterol check. Getting the signs and rough sizes of these right should get close to that ceiling. The hinges capture the main known nonlinearities, in BMI and age.

## Dev results (1 evaluation used of 10)
AUROC 0.8257, accuracy 0.8663, sensitivity 0.180, specificity 0.977, predicted positive 4.4% (50,000 respondents).

The intercept puts the score > 0 cutoff at a high risk level, so only 4.4% are predicted positive against a base rate of about 14%. This does not affect AUROC, the target metric, so I left it unchanged.
