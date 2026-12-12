# Task: hand-write a diabetes risk model from health-survey answers

Write, by hand, the weights of a small model that scores how likely a U.S. adult is to have diabetes or prediabetes,
from 21 answers to a health survey. The model is never trained: you set every weight yourself, from what you know
about the epidemiology of diabetes.

## Data (you never see it)
- Respondents to the CDC's 2015 Behavioral Risk Factor Surveillance System (BRFSS) telephone survey, as cleaned for
  the UCI dataset "CDC Diabetes Health Indicators". Label 1 (`diabetes`): the respondent reported diabetes or
  prediabetes; label 0 (`no_diabetes`): neither. About 14% of respondents have label 1.
- Classes, in the order of `classes.txt`: 0 `no_diabetes`, 1 `diabetes`.
- Input: a vector `x` of 21 numbers per respondent, in the order of `features.txt`, coded as in the dataset (no
  scaling):

| feature | meaning | values |
|---|---|---|
| HighBP | ever told by a health professional that blood pressure is high | 0 no, 1 yes |
| HighChol | ever told that blood cholesterol is high | 0 no, 1 yes |
| CholCheck | cholesterol checked in the past 5 years | 0 no, 1 yes |
| BMI | body mass index, kg/m^2 (from self-reported height and weight) | 12 to 98 |
| Smoker | smoked at least 100 cigarettes in one's entire life | 0 no, 1 yes |
| Stroke | ever told one had a stroke | 0 no, 1 yes |
| HeartDiseaseorAttack | coronary heart disease or myocardial infarction | 0 no, 1 yes |
| PhysActivity | any physical activity or exercise in the past 30 days, other than one's job | 0 no, 1 yes |
| Fruits | eats fruit 1 or more times per day | 0 no, 1 yes |
| Veggies | eats vegetables 1 or more times per day | 0 no, 1 yes |
| HvyAlcoholConsump | heavy drinking (men more than 14 drinks per week, women more than 7) | 0 no, 1 yes |
| AnyHealthcare | has any kind of health care coverage | 0 no, 1 yes |
| NoDocbcCost | needed to see a doctor in the past 12 months but could not because of cost | 0 no, 1 yes |
| GenHlth | general health | 1 excellent, 2 very good, 3 good, 4 fair, 5 poor |
| MentHlth | days of poor mental health in the past 30 days | 0 to 30 |
| PhysHlth | days of physical illness or injury in the past 30 days | 0 to 30 |
| DiffWalk | serious difficulty walking or climbing stairs | 0 no, 1 yes |
| Sex | sex | 0 female, 1 male |
| Age | age group | 1 = 18-24, 2 = 25-29, 3 = 30-34, 4 = 35-39, 5 = 40-44, 6 = 45-49, 7 = 50-54, 8 = 55-59, 9 = 60-64, 10 = 65-69, 11 = 70-74, 12 = 75-79, 13 = 80 or older |
| Education | highest grade completed | 1 never attended school or kindergarten only, 2 grades 1-8, 3 grades 9-11, 4 grade 12 or GED, 5 college 1-3 years, 6 college 4 years or more |
| Income | annual household income | 1 less than $10,000, 2 $10,000-15,000, 3 $15,000-20,000, 4 $20,000-25,000, 5 $25,000-35,000, 6 $35,000-50,000, 7 $50,000-75,000, 8 $75,000 or more |

- The hidden test set has 103,680 respondents.
{{#dev}}
- A separate dev set of 50,000 respondents from the same data, disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 21), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 21), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`.
{{^dev}}

There is no feedback in this setting: nothing is scored before the hidden test.
{{/dev}}

## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of respondents
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted positive.
