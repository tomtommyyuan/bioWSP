# Hand-written diabetes risk model

## What the model does
The model is a logistic-style log-odds score with a few ReLU "hinge" units that bend two of the inputs into piecewise-linear curves. Only the `diabetes` row of the weights is nonzero, so the score is the log-odds of diabetes or prediabetes.

Linear terms are per raw unit, all set by hand from known epidemiology:
- **Strongest risk factors:** CholCheck +1.2 (people who were screened are more likely to have been diagnosed), HighBP +0.75, HighChol +0.6, GenHlth +0.55 per level, BMI +0.075 per kg/m², Age +0.16 per 5-year group, male sex +0.27.
- **Comorbidities:** heart disease +0.25, stroke +0.15, difficulty walking +0.12.
- **Lower reported diabetes:** heavy alcohol use −0.75 (a known inverse association in BRFSS), income −0.06 per level, education −0.03 per level, plus small negative weights for physical activity, fruit and vegetables.
- **Near zero:** smoking, mental-health days, physical-health days (mostly covered by GenHlth and DiffWalk), healthcare coverage, and skipping the doctor because of cost.
- **Intercept:** −8.

The four hidden units (H=4) bend these curves:
- **BMI:** the slope gets smaller above 35 and again above 50, because risk keeps rising in severe obesity but more slowly, and very high self-reported BMIs are often errors.
- **Age:** the slope gets smaller after age group 10 (65–69) and turns down after group 12. Diabetes prevalence levels off and then dips at 80+ (survivor effect).

## Why I expect it to work
Earlier analyses of this dataset found that most of the signal is in GenHlth, HighBP, BMI, Age, HighChol and CholCheck, and that a near-linear log-odds model already ranks people about as well as more complex models do. The weights follow the direction and rough size of those associations. The hinges add the main known nonlinearities.

## Dev results
I made one dev evaluation (1 of 10 used):

AUROC **0.8259**, accuracy 0.8585, sensitivity 0.306, specificity 0.948, predicted positive 8.7% (50,000 respondents).

That is about what a fitted logistic regression gets on this data. I made no more dev runs, to avoid tuning the weights to the dev set. The intercept only moves the score > 0 threshold. It does not change the AUROC.
