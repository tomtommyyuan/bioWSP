# Hand-set model for CAP >= 274 dB/m

**What it does.** The score is a logistic-style risk score built in the spirit of the Fatty Liver Index (FLI) and the
Hepatic Steatosis Index (HSI). It uses a hidden layer of 36 ReLU units, used only as fixed piecewise-linear curves:
- **Log terms** for skewed labs. Each is a piecewise-linear ln() with knots spaced on a log scale. Each curve is flat
  below its first knot and above its last, so extreme outliers cannot dominate the score:
  - triglycerides +0.85·ln
  - ALT +0.90·ln
  - AST −0.65·ln (together with ALT this gives the ALT/AST ratio, which is typical of NAFLD)
  - GGT +0.35·ln
- **Adiposity**, the strongest predictor of CAP:
  - waist +0.055 per cm
  - BMI +0.07 per unit
  - hip −0.015 per cm (at a fixed waist, larger hips mean less central fat)
- **Glycaemia and metabolic factors:**
  - told diabetes +0.5, borderline +0.35
  - HbA1c +0.3 per %, capped above 9%
  - serum glucose +0.003 per mg/dL, capped above 250
  - uric acid +0.12 per mg/dL
  - WBC +0.04, cholesterol +0.002, total bilirubin −0.2 (small effects)
- **Demographics:**
  - male +0.3
  - age +0.02 per year up to 60, then a slight decline
- **Missing values:** the missing-value indicators have zero weight, because missing measurements are filled with
  typical values, and the core inputs are always measured.
- **Intercept:** set by a rule rather than fitted. A participant with the training-median values scores −0.35, which
  puts the decision boundary near the 40% prevalence of label 1.

**Why it should work.** CAP-defined steatosis in NHANES is driven mainly by central obesity, then by
hypertriglyceridaemia, raised ALT/GGT and insulin resistance or diabetes, with smaller effects of male sex, age and
uric acid. FLI and HSI, which combine these same quantities, reach AUROCs of about 0.8 against CAP in NHANES. This
model adds the ALT/AST ratio, glycaemia and capped transforms to make the ranking more robust.

**Checks done.** `check.py` passes. A set of hand-made test profiles gives sensible, monotone scores
(`personas.py`):

| Profile | Score |
|---|---|
| Lean young woman | −3.4 |
| Median participant | −0.35 |
| Obese man with diabetes | +4.3 |

No real data was seen, so the actual test performance is unknown.
