# Final model: hand-set linear predictor of bronchodilator FEV1 change (mL)

`weights.py` returns a linear model only (`W0`, `b`, no hidden layer). Every coefficient is in mL per
training SD of a standardized input. All of them were set from prior knowledge of airway reversibility:

| input | mL / SD | reason |
|---|---|---|
| age_years | -18 | older people show smaller absolute reversibility |
| sex_code (larger = female) | -8 | men respond more in mL, partly because their lungs are larger |
| height_cm | +5 | lung size |
| baseline_fvc_ml | +45 | the main size term: the mL change scales with how much lung there is |
| baseline_fev1_fvc | -12 | at a given size, more obstruction gives more room to reverse |
| baseline_fef25_75_ml_s | -5 | lower mid-flows point to small-airway obstruction, so more response |
| current_smoker | +5 | small acute effect |
| wheeze_past_year | +22 | an asthma-like phenotype is the strongest clinical marker of reversibility |
| baseline FEV1, PEF, ever-smoked, missingness flags | 0 | either redundant with FVC and the ratio, or no clear prior |

The intercept is set from the training medians in TASK.md so that a person at the median on every input is
predicted to change by 143 mL, the training median. That anchor suits an MAE objective. Total amplitude is
kept modest: with a target this noisy, shrinking towards the median is best for MAE.

## Dev results (`eval_dev.py`, 334 people of 2009-2010; 5 of 10 runs used)
| run | model | MAE | RMSE | R2 | Spearman |
|---|---|---|---|---|---|
| 1 | first prior (FVC +30, ratio -22, wheeze +15, age -12) | 115.04 | 157.76 | 0.134 | 0.346 |
| 2 | constant 143 mL (comparator) | 123.34 | 171.64 | -0.025 | 0 |
| 3 | run 1 with every coefficient ×1.6 | 117.83 | 156.85 | 0.144 | 0.346 |
| 4 | more weight on size (FVC +45, ratio -12) | 114.57 | 157.16 | 0.141 | 0.349 |
| 5 | **final**: run 4 plus wheeze +22 and age -18 | **112.76** | 154.17 | 0.173 | 0.388 |

The final model is about 10.6 mL (8.6%) better in MAE than the constant median. Run 3 showed that larger
coefficients lower RMSE but raise MAE, so I kept the amplitude modest. The three changes after run 1 were
each a single guided by physiology, and the gains are small (about 2 mL in total). Some of that gain is
probably dev-set noise, so I stopped there rather than tune further against dev. I expect it to carry to the
2011-2012 cycle because it uses only a few stable physiological links (size, age, wheeze, obstruction) with
small weights.
