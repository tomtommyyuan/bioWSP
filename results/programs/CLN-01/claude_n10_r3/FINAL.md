# Final model: hand-set diabetes risk score

## What it does
`weights.py` builds a log-odds score for diabetes or prediabetes. Only the `diabetes` row of the weights is non-zero, so
`score = logits[1] - logits[0]` is that row alone. No weight was fitted to data. Each one is set by hand from what is
known about the epidemiology of diabetes.

**Linear part (W0, b)**, in log-odds per unit of the raw feature:
- Strongest positive factors:
  - general health: +0.55 per level
  - age: +0.16 per 5-year group
  - BMI: +0.075 per kg/m²
  - high blood pressure: +0.75
  - high cholesterol: +0.58
  - male sex: +0.27
- CholCheck: +1.2. People who have not had blood tests in the last 5 years are rarely diagnosed, so even prediabetes
  goes unreported.
- Smaller positive factors: heart disease +0.25, stroke +0.15, difficulty walking +0.12.
- Heavy drinking: −0.75. In BRFSS it goes with lower reported diabetes, partly because people who are already sick
  stop drinking.
- Socioeconomic factors are small and negative: income −0.06 per level, education −0.03 per level.
- Diet, exercise, smoking, mental and physical health days, and healthcare access are near zero. Once general health
  and BMI are in the model they add little.
- Intercept −8.3. This puts about 5% of people above 0. That number only affects the thresholded statistics, not the
  ranking.

**Hidden layer (H=6 ReLU hinges)** that add non-linear shape to single features:
- BMI: the slope rises above 25 (+0.02) and flattens above 35 (−0.045) and above 45 (−0.025). Risk levels off in
  severe obesity, and very high self-reported values are often wrong.
- Age: the slope weakens after 65–69 (−0.10) and turns slightly negative at 75+ (−0.12). This is the survivor and
  plateau effect in older age groups.
- GenHlth: going from fair to poor adds less than the earlier steps (−0.15).

## Why I expect it to work
The main known drivers are general health, BMI, age, blood pressure and cholesterol. Their signs and relative sizes are
well established, and for ranking (AUROC) what matters most is getting those right. Fitted additive models on this
dataset reach an AUROC of about 0.82–0.83, so a careful hand-set additive score should come close to that.

## Dev results (50,000 respondents; 2 of 10 evaluations used)
| version | AUROC | accuracy | sensitivity | specificity | predicted positive |
|---|---|---|---|---|---|
| linear + 4 hinges (BMI 35/45, Age 10/12) | 0.8259 | 0.8657 | 0.197 | 0.974 | 5.0% |
| **final**: + GenHlth 3 and BMI 25 hinges | **0.8261** | 0.8657 | 0.212 | 0.972 | 5.4% |

Sensitivity is low because 0 is a conservative cutoff. A lower threshold would catch more cases, but that does not
change the AUROC, which was the goal.
