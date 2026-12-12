# Task: hand-write a coronary heart disease risk model from health-survey answers

Write, by hand, the weights of a small model that scores how likely a U.S. adult is to report coronary heart disease
or a heart attack, from 21 answers to a health survey. The model is never trained: you set every weight yourself, from
what you know about the epidemiology of cardiovascular disease.

## Data (you never see it)
- Respondents to the CDC's 2025 Behavioral Risk Factor Surveillance System (BRFSS) telephone survey of U.S. adults
  in 50 of its reporting areas (three states are absent from the 2025 file, and two territories are present), so
  the respondents are not a nationally representative sample,
  with the survey's variables recoded to the coding of the UCI dataset "CDC Diabetes Health Indicators" (which was
  built from BRFSS 2015). Respondents with a missing, "don't know" or refused answer to any of the 22 variables (the
  label and the 21 inputs) are left out, and so are respondents for whom the survey itself leaves the body-mass index
  blank although they answered: it does that for pregnant respondents and when the computed index falls outside the
  range the survey accepts. Respondents are not weighted.
- Label 1 (`chd_or_mi`): the respondent answered yes to "(Ever told) you had a heart attack, also called a myocardial
  infarction?" or to "(Ever told) (you had) angina or coronary heart disease?" (BRFSS's calculated variable _MICHD);
  label 0 (`no_chd_or_mi`): no to both. About 9.3% of respondents have label 1.
- Classes, in the order of `classes.txt`: 0 `no_chd_or_mi`, 1 `chd_or_mi`.
- Input: a vector `x` of 21 numbers per respondent, in the order of `features.txt`, coded as follows (no
  further scaling):

| feature | meaning | values |
|---|---|---|
| Diabetes_binary | ever told one had diabetes; diabetes only during pregnancy, prediabetes and borderline diabetes count as no | 0 no, 1 yes |
| HighBP | ever told by a doctor, nurse or other health professional that one has high blood pressure; only during pregnancy, and borderline high, pre-hypertensive or elevated, count as no | 0 no, 1 yes |
| HighChol | ever told by a doctor, nurse or other health professional that one's cholesterol is high | 0 no, 1 yes |
| CholCheck | cholesterol checked in the past 5 years | 0 no, 1 yes |
| BMI | body mass index, kg/m^2, from self-reported height and weight, rounded to an integer | 12 to 95 |
| Smoker | smoked at least 100 cigarettes in one's entire life | 0 no, 1 yes |
| Stroke | ever told one had a stroke | 0 no, 1 yes |
| PhysActivity | any physical activity or exercise in the past 30 days, other than one's regular job | 0 no, 1 yes |
| Fruits | eats fruit (including 100% fruit juice) 1 or more times per day | 0 no, 1 yes |
| Veggies | eats vegetables 1 or more times per day (dark green vegetables, french fries, other potatoes and other vegetables) | 0 no, 1 yes |
| HvyAlcoholConsump | heavy drinking (men more than 14 drinks per week, women more than 7) | 0 no, 1 yes |
| AnyHealthcare | has some form of health care coverage (from the question on one's primary source of coverage) | 0 no, 1 yes |
| NoDocbcCost | needed to see a doctor in the past 12 months but could not because one could not afford it | 0 no, 1 yes |
| GenHlth | general health | 1 excellent, 2 very good, 3 good, 4 fair, 5 poor |
| MentHlth | days in the past 30 when one's mental health (stress, depression, problems with emotions) was not good | 0 to 30 |
| PhysHlth | days in the past 30 when one's physical health (physical illness and injury) was not good | 0 to 30 |
| DiffWalk | serious difficulty walking or climbing stairs | 0 no, 1 yes |
| Sex | sex | 0 female, 1 male |
| Age | age group | 1 = 18-24, 2 = 25-29, 3 = 30-34, 4 = 35-39, 5 = 40-44, 6 = 45-49, 7 = 50-54, 8 = 55-59, 9 = 60-64, 10 = 65-69, 11 = 70-74, 12 = 75-79, 13 = 80 or older |
| Education | highest grade completed | 1 never attended school or kindergarten only, 2 grades 1-8, 3 grades 9-11, 4 grade 12 or GED, 5 college 1-3 years, 6 college 4 years or more |
| Income | annual household income (nominal dollars) | 1 less than $10,000, 2 $10,000-15,000, 3 $15,000-20,000, 4 $20,000-25,000, 5 $25,000-35,000, 6 $35,000-50,000, 7 $50,000-75,000, 8 $75,000 or more |

- The hidden test set has 80,438 respondents (7,519 with label 1).
{{#dev}}
- A dev set of 40,218 respondents (3,759 with label 1) from the same data, disjoint from the test set, can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 21), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 21), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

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
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the respondents
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted positive.
