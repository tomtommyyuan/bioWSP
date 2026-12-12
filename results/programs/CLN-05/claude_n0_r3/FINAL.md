# Hand-written CHD/MI risk model

`weights.py` builds a logistic-style score (log-odds of `chd_or_mi`) entirely from hand-set constants; nothing is fitted.

## Linear part (log-odds per unit)
- Age +0.27 per 5-year band (dominant factor; ~3.2 logits from 18-24 to 80+), male sex +0.95.
- Cardiometabolic history: HighBP +0.60, HighChol +0.65, Diabetes +0.35, Stroke +0.90, ever-smoker +0.35.
- CholCheck +0.50 (people with diagnosed CHD almost always have lipid testing), AnyHealthcare +0.10.
- Health status: GenHlth +0.50 per level (strong in BRFSS), DiffWalk +0.30, PhysHlth +0.005/day, MentHlth +0.003/day.
- Socioeconomic: Income −0.06 per level, Education −0.03 per level, NoDocbcCost +0.20.
- Lifestyle (small after adjustment): PhysActivity −0.05, Veggies −0.02, heavy drinking −0.30 (survey heavy drinkers
  are younger and healthier, and sick people quit).
- Intercept −7.6, chosen so typical respondents land near the ~9% base rate on the probability scale.

## Hidden ReLU units (H=4)
1. Male × (Age − 60–64 band)+, weight −0.10: the male excess risk narrows at older ages.
2. (BMI − 30)+ × 0.012: mild extra obesity risk beyond what BP/cholesterol/diabetes already capture.
3. (20 − BMI)+ × 0.03: low BMI as a frailty marker.
4. (3 − Age)+ × 0.10: risk flattens over the youngest age bands.

## Why it should work
On BRFSS-derived heart-disease data, risk is driven mainly by age, sex, self-rated general health, and
diagnosed hypertension, high cholesterol, diabetes and stroke. Fitted logistic models on these data reach an
AUROC of about 0.83–0.85, and the coefficients here are set to similar sizes and signs. Only the ranking matters
for AUROC, so getting the relative weights right is what counts. Some example scores (from `profiles.py`): a
healthy young woman gets p≈0.002, a healthy 55-year-old man p≈0.03, a 70-year-old man with high blood pressure and
high cholesterol p≈0.16, and a frail 80-year-old man with several conditions p≈0.92. Because score > 0 means p > 0.5,
the model will predict few people as positive (high specificity, low sensitivity), which is expected at a 9% base rate.
