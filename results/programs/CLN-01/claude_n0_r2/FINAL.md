# Hand-written diabetes/prediabetes risk model

## What it does
The model is a logistic-style risk score. The `diabetes` logit is a sum of log-odds contributions that I set by hand, and the `no_diabetes` logit is always 0. On top of that there are 3 ReLU hinges for known nonlinear effects (H = 3).

Main contributions (log-odds):
- **BMI**: +0.08 per kg/m². The slope gets smaller above 35 and nearly flat above 45, because extreme self-reported BMIs are noisy and risk levels off.
- **Age**: +0.17 per 5-year group, up to 65–69. After that it dips slightly (a survivor effect, plus fewer older adults being newly diagnosed).
- **General health**: +0.55 per step from excellent to poor. Self-rated health strongly reflects having diabetes.
- **High blood pressure** +0.75, **high cholesterol** +0.58, **male sex** +0.27, **heart disease** +0.25, **stroke** +0.15, **difficulty walking** +0.12.
- **CholCheck** +1.2. People who never had a cholesterol check have had little contact with the health system, so they are rarely diagnosed.
- **Heavy drinking** −0.75. In cross-sectional surveys like this one, heavy drinkers report less diabetes (the "sick quitter" effect and reverse causation).
- Small effects: income −0.06 per level, education −0.03 per level, physical activity, fruit and vegetables slightly protective. Days of poor mental and physical health have slightly negative weights, because their effect is already captured by general health and difficulty walking. Smoking has a weight of 0.
- Intercept −8.7, chosen so the predicted probabilities roughly match the 14% base rate. This only affects accuracy and sensitivity, not AUROC.

## Why I expect it to work
Logistic models on these BRFSS indicators typically reach an AUROC of about 0.82. Nearly all of that signal comes from BMI, age, general health, high blood pressure, high cholesterol, CholCheck and income. The weights here have the signs and relative sizes reported in the epidemiology literature and in published analyses of this dataset. The hinges add the main known nonlinearities (BMI flattening and the age plateau) without the risk of overfitting. Since only the ranking matters, small errors in individual weight sizes should cost little AUROC.

Checked with `python3 check.py` (OK) and with hand-built profiles in `probe.py`: a healthy middle-aged woman scores p≈0.03, a young healthy adult p≈0.004, and an older obese man with hypertension and fair health p≈0.6.
