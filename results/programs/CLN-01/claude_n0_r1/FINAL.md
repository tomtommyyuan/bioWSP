# Hand-written diabetes risk model

`weights.py` holds a logistic-style risk score with three hinge units. The score is the log-odds of diabetes or prediabetes. All weights sit on the `diabetes` logit, and the `no_diabetes` logit is always 0.

## Linear part (log-odds per unit)
- **Strong positive:**
  - General health: +0.55 per level, which gives about 2.2 between excellent and poor.
  - Age: +0.14 per 5-year band.
  - BMI: +0.065 per kg/m².
  - High blood pressure: +0.75.
  - High cholesterol: +0.58.
  - Cholesterol checked in the past 5 years: +1.2. People who are never screened are rarely diagnosed.
- **Moderate positive:** male sex +0.27, heart disease +0.25, stroke +0.18, difficulty walking +0.12.
- **Negative:**
  - Heavy alcohol use: −0.70. In BRFSS, heavy drinkers report diabetes much less often, partly because people who are ill drink less.
  - Income: −0.06 per band.
  - Education: −0.03 per level.
  - Small protective effects for physical activity, fruit and vegetables.
  - Small negative effects for days of poor physical or mental health, because general health already captures that signal.
- **Near zero:** smoking, health coverage, skipping the doctor because of cost.
- **Intercept:** −7.6. With it, an average adult scores about 4%, a typical high-risk profile about 60%, and a young, healthy adult about 1%. This only affects the score > 0 threshold, not the ranking.

## Hidden layer (3 ReLU hinges)
- **BMI above 35:** the slope drops by 0.025, and above 48 by another 0.04, so BMI stops adding risk at extreme values. The risk curve levels off in severe obesity, and some extreme BMI values are reporting errors.
- **Age above band 11 (70–74):** the slope drops by 0.20, so risk levels off and then falls slightly at the oldest ages. Diabetes prevalence peaks around ages 65–79.

## Why it should work
The features and directions are the established risk factors for type 2 diabetes. The effect sizes are close to what an adjusted logistic regression typically shows on this BRFSS extract, where general health, BMI, age, high blood pressure and high cholesterol dominate. A fitted logistic model on this data usually reaches an AUROC of about 0.82. These hand-set weights have the same structure, so I expect an AUROC of roughly 0.80–0.82.

The intercept is set close to the true 14% prevalence, so with score > 0 the model will flag only a small share of respondents. Expect high specificity and low sensitivity at that threshold. AUROC does not depend on the threshold.

## Checks run
`python3 check.py` passed. I also scored three hand-made profiles with `probe.py` (no fitting) to confirm the probabilities are plausible. There is no real data in this setting, so the AUROC estimate above is untested.
