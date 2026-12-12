# Hand-set model for liver stiffness >= 8 kPa (NHANES VCTE)

## What the model does
The score is an additive log-odds model: a sum of hand-chosen contributions, one per feature, plus a bias.
Most features enter through a piecewise-linear curve. Each curve is built from ReLU hinges in the hidden
layer (H = 64, one unit per knot) and is flat beyond its outermost knots, so extreme values can't take over
the score. The class-0 logit is 0, and the class-1 logit is the score. Nothing was fitted.

Contributions (log-odds, relative to a typical healthy value):
- **Liver injury, on a log scale:** AST is the strongest of these at 1.1·ln(AST/25). ALT gets 0.35·ln and
  GGT 0.5·ln. Because ALT weighs less than AST, a high AST/ALT ratio raises the score.
- **Advanced fibrosis / portal hypertension:** low platelets (+0.6 at 150, +1.2 at 100) and low albumin
  (+0.9 at 3.0 g/dL). Bilirubin, ALP and globulin above normal add small amounts.
- **Metabolic / adiposity:** BMI (+0.7 at 30, +1.85 at 45) and waist circumference (0 at 75 cm, rising
  linearly to +2.0 at 140 cm). Obesity raises both the risk of steatohepatitis and the measured stiffness.
  Diagnosed diabetes adds +0.8 and borderline diabetes +0.35. HbA1c, serum glucose, triglycerides and uric
  acid each add a little.
- **Other:** age (+1.1 from 20 to 80), male sex (+0.25), and a little for RDW and creatinine (congestion and
  chronic illness).
- Missing labs are filled with healthy values, so they contribute about 0. The missing-indicator inputs are
  not used.

## Why I expect it to work
Elevated stiffness in the general U.S. population mostly comes from metabolic liver disease. Its strongest
correlates are central obesity, diabetes and the aminotransferases and GGT. The fibrosis signals that FIB-4
and NAFLD-type scores use (high AST relative to ALT, low platelets, low albumin, older age) pick out the
more advanced cases. Working on a log scale and capping each curve keeps outliers from dominating the
ranking.

## Dev results (1,431 participants, 143 positive)
- Run 1 (waist curve up to +1.3, bias −4.0): AUROC 0.8342, accuracy 0.855, sensitivity 0.573,
  specificity 0.886, predicted positive 16.0%.
- Run 2, the final model (waist curve up to +2.0, bias −4.3): AUROC 0.8360, accuracy 0.850,
  sensitivity 0.622, specificity 0.875, predicted positive 17.5%.

I made only these two dev evaluations. The difference between them is within noise. I kept the second
because it matches prior knowledge about how strongly adiposity affects VCTE stiffness. `probe.py` is a
small helper that scores made-up example patients; it is not part of the model.
