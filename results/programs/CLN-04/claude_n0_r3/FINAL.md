# Hand-set model: liver stiffness >= 8 kPa from routine NHANES measures

## What the model does
`score` works like a log-odds score made of additive pieces, and every weight was written by hand. No data was used
and nothing was fitted.

- **Linear terms (W0):** age +0.015 per year; male +0.30; diabetes ("yes") +0.70; borderline diabetes +0.25;
  globulin +0.25 per g/dL; uric acid +0.05 per mg/dL.
- **Hidden layer (H = 55 ReLU units):** each unit is `relu(x - knot)` on a single input. Each group of units
  builds a piecewise-linear curve through hand-chosen (knot, log-odds) points, and the curve is flat beyond its first
  and last knots, so outliers have a bounded effect. The curves are:
  - **AST**: about 1.4·log(AST/25), from -0.7 at 15 U/L to +2.7 at 200 U/L or more. This is the strongest lab marker
    of liver injury and fibrosis.
  - **GGT**: about 0.6·log(GGT/25), capped at 400 IU/L (fatty liver disease, alcohol, cholestasis).
  - **ALT**: weak and positive, about +0.3 at most, because most of its signal is shared with AST.
  - **Platelets**: 0 at 250, +0.8 at 150, +2.0 at 60 or below (portal hypertension or advanced fibrosis).
  - **BMI**: -0.25 at 18, +0.7 at 32, +1.8 at 55. **Waist circumference**: up to +0.9 more between 80 and 140 cm.
    Obesity and central fat are the main drivers of high stiffness in the general population.
  - **HbA1c** (up to +0.65), **low albumin** (+0.9 at 3.0 g/dL), **bilirubin**, **ALP**, **creatinine**,
    **triglycerides** and **RDW**: smaller, capped effects.
- **Intercept:** set so that an average U.S. adult (age 50, BMI 29.5, waist 100 cm, no diabetes, normal labs) scores
  about -2.3, which is about a 10% probability. Because of this, `score > 0` flags only high-risk people.

Missing measurements take the healthy fill-in value, so they add little or nothing. The missing-value indicators are
not used.

## Why I expect it to work
In population VCTE studies (NHANES 2017-2020 and others), the strongest predictors of a high LSM are BMI and waist
circumference, type 2 diabetes and blood glucose, and the liver injury enzymes AST and GGT. Simple fibrosis scores
built from age, AST, ALT and platelets (FIB-4, APRI) do only moderately well on their own in the general population,
because most of the LSM ≥ 8 cases there are metabolic (fatty liver disease with obesity). This model combines both
parts: the metabolic axis (BMI, waist, diabetes, HbA1c, triglycerides) and the fibrosis or liver-injury axis (AST,
GGT, platelets, albumin, bilirubin, globulin, age). Using log-shaped, capped curves keeps extreme lab values from
dominating the ranking.

## Checks run
`python3 check.py` passes. `probe.py` is a script I wrote to score made-up profiles. It gives -3.8 for a young lean
woman, -2.3 for an average adult, -0.9 for severe obesity alone, +0.9 for an obese diabetic man with mildly raised
enzymes, and +2.5 for a cirrhosis-like profile. That order matches what I expected. None of this has been tested on
real data.
