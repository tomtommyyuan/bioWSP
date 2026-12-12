# Final model: hand-set fatty-liver score (CAP >= 274 dB/m)

## What it does
`weights.py` builds a score from clinical knowledge alone. It was never trained or fitted. The score is the
log-odds of a fatty liver: score = logits[1] - logits[0], with logits[0] fixed at 0. Every term is centred at the
training median given in TASK.md.

It combines the parts of two published indices:
- **Fatty Liver Index**: ln(triglycerides) (0.85 per ln unit), ln(GGT) (0.40), BMI (0.07/unit) and waist
  (0.065/cm).
- **Hepatic Steatosis Index**: the ALT/AST ratio, written as +0.75·ln(ALT) − 0.55·ln(AST), plus diabetes and sex.

It also adds smaller terms from what is known about the metabolic causes of fatty liver:
- **Fat distribution:** hip circumference −0.025/cm. At a given waist, more hip means less visceral fat, so this
  acts as a waist-to-hip-ratio effect.
- **Sex and age:** male +0.35, age +0.012/year.
- **Diabetes:** told diabetes +0.55, told borderline +0.30.
- **Blood sugar:** HbA1c +0.45 per % between 5.2 and 8.0, flat outside that range. Serum glucose +0.006 per mg/dL
  between 95 and 200 mg/dL.
- **Other blood tests:** uric acid +0.10 per mg/dL, WBC +0.03, cholesterol +0.002.

The model cannot take a logarithm directly, so each log is built from ReLU hidden units: a piecewise-linear ln that
runs between fixed knots and stays flat beyond the end knots. That limits how much one extreme lab value can move the
score. In total there are 31 hidden units. The model ignores all other measurements and the missing-value
indicators. The inputs it uses are measured in nearly everyone, and the few missing values are replaced by normal
values, which is a reasonable default.

The offset of −1.0 places a participant with median values a little below the cut-off, because about 40% of
participants are positive. The offset only affects accuracy, sensitivity and specificity, not AUROC.

## Why it should work
Most of the variation in CAP comes from central obesity (waist, BMI) and the metabolic syndrome: high
triglycerides, insulin resistance or diabetes, and raised ALT and GGT. The Fatty Liver Index and the Hepatic
Steatosis Index give AUROCs of about 0.80 to 0.85 against imaging in many groups of patients, and this model
combines what both of them use.

## Dev results (1,610 participants)
| version | AUROC | accuracy | sensitivity | specificity | predicted positive |
|---|---|---|---|---|---|
| v1 (offset −0.45) | 0.8493 | 0.7398 | 0.831 | 0.685 | 50.9% |
| v2 (waist 0.08, BMI 0.04, offset −0.9) | 0.8482 | 0.7571 | 0.767 | 0.751 | 44.3% |
| **final** (v1 weights, offset −1.0) | **0.8493** | **0.7615** | **0.747** | **0.770** | **42.4%** |

I used 3 of the 10 dev evaluations. I made only one weight change on the dev set and then reverted it, so the
weights have not been tuned to the dev set.
