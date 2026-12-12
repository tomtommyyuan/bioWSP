# Final model: a hand-set linear model of the bronchodilator FEV1 change (mL)

`prediction = W0 @ x + b`. There is no hidden layer and nothing was fitted.

## Weights (mL per +1 standardized unit)
| input | weight | reason |
|---|---|---|
| baseline_fvc_ml | +40 | The absolute mL response grows with lung size. In obstructed adults the FEV1 gain is roughly in proportion to the volume that is available. |
| baseline_fev1_fvc | -30 | A lower ratio means more airflow obstruction, and so more airway calibre that can be reversed. |
| age_years | -10 | Older people respond less in absolute terms, beyond what lung size already explains. |
| sex_code | -10 | Women (the higher code) respond about 20 mL less from male to female, after lung size. |
| height_cm | +5 | Body size not already captured by the measured FVC. |
| baseline_fef25_75_ml_s | -5 | Worse small-airway flow points slightly to more reversibility. |
| wheeze_past_year | +8 | About +20 mL for wheeze "yes". Wheeze marks an asthma-like, reversible phenotype. |
| everything else | 0 | FEV1 is left at 0 because FVC × ratio already carries it, which avoids collinearity. Smoking status, PEF and the missingness flags have no clear direction in the literature, so they also stay at 0. |

The intercept is set so that a person at the training medians of every input gets 140 mL. The training median change is 143 mL.

## Why I expect it to work
- **The loss is mean absolute error**, so the best prediction is the conditional median. Bronchodilator response is noisy: within-person repeatability alone is about ±100 mL. For both reasons every effect is kept small and the predictions stay close to the median.
- **The predictions only spread to about 60–250 mL** across the 1st–99th percentile range of each input. That is a modest, safe adjustment around the median.
- **The model should hold in the 2011–2012 cycle.** It uses only well-established physiological directions (lung size, degree of obstruction, sex, age, wheeze), so it should carry over between cycles.
- **At worst it is close to the constant-median comparator.** If the signal turns out to be weak, the shrunken weights keep the error near what predicting 143 mL for everyone would give.

## Checks
`python3 check.py` passes: W0 has shape (1, 13) with 7 nonzero entries. I did not check the model on any real data, because there is no feedback in this setting.
