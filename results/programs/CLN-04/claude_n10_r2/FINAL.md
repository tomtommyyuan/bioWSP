# Final model: hand-set additive log-odds score for liver stiffness >= 8 kPa

## What it does
`weights.py` builds an additive (GAM-like) logistic score. Every weight was written by hand; nothing was fitted.

- **Hidden layer (H = 64 ReLU units):** each unit is a hinge `relu(x_j - knot)` on one input. Several hinges together
  make a piecewise-linear curve that is **flat beyond its outer knots**, so extreme or erroneous values are capped.
  `W2` holds the slope changes. Curves (contribution to the log-odds):
  - AST: 1.5·ln(AST/22), from 12 to 300 U/L. This is the strongest lab marker of liver injury and fibrosis.
  - GGT: 0.6·ln(GGT/25), from 10 to 600. It tracks NAFLD, alcohol and cholestasis.
  - ALT: 0.35·ln(ALT/22). It reflects steatohepatitis activity and is weaker once AST is known.
  - ALP: 0.5·ln(ALP/70).
  - Platelets: rise as the count falls (+0.6 at 150, +1.2 at 100, +2.0 at 50), because low platelets point to portal
    hypertension. Above 250 the curve is nearly flat.
  - Albumin: rises below 4.2 g/dL (+0.9 at 3.5, +2.0 at 2.5), reflecting loss of the liver's ability to make proteins.
  - Total bilirubin: rises above 1.0 mg/dL.
  - Waist circumference (−1.2 at 70 cm up to +2.6 at 150 cm) and BMI (−0.2 at 20 up to +1.4 at 60). Central obesity is
    the main driver of high stiffness in the general U.S. population, both through fatty liver disease and through
    the measurement itself.
  - HbA1c (from 5.5 % up to 10 %), triglycerides (small effect), RDW (small effect; chronic liver disease and congestion).
- **Linear part (`W0`):** age +0.015/yr, male +0.3, told diabetes +0.6, borderline diabetes +0.25,
  globulin +0.15 per g/dL, uric acid +0.04 per mg/dL.
- A missing measurement takes the imputed healthy value, so it adds roughly the reference contribution.
- The bias (−3.2 at the reference profile) puts a healthy 45-year-old at about 3 % and is set so that about 10–15 %
  of people score above 0.

## Why I expect it to work
Stiffness of 8 kPa or more in a population sample comes mostly from metabolic fatty liver disease (obesity, diabetes,
high aminotransferases and GGT). The rarer advanced fibrosis or cirrhosis shows up as high AST, low platelets, low
albumin and high bilirubin, the same signals that FIB-4, NFS and APRI use. Fitting these on a log scale and capping
them keeps the score monotone and robust when it moves to the 2021–2023 cycle.

## Dev results (2017–March 2020 dev set, 1,431 participants, 143 positives)
| version | AUROC | accuracy | sensitivity | specificity | predicted positive |
|---|---|---|---|---|---|
| v1 | 0.8362 | 0.8756 | 0.469 | 0.921 | 11.8 % |
| v2 (final, steeper waist curve) | **0.8376** | 0.8672 | 0.545 | 0.903 | 14.2 % |

I used 2 of the 10 dev evaluations. The difference between v1 and v2 is within noise. I kept v2 because the change has
a domain reason (obesity is the main driver of stiffness), and I stopped there to avoid tuning to the dev set.
`probe.py` is a small sanity check that scores hand-made profiles (healthy, obese diabetic, cirrhosis, extreme
outliers) through `python3 run.py probe.py`.
