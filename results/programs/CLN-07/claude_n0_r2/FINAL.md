# Hand-set model for CAP >= 274 dB/m (hepatic steatosis)

`weights.py` builds a logistic-style score (the logit of steatosis goes in the `cap_274_or_more` row; the other row is
zero). Nothing was fitted. Every weight is a prior taken from the clinical literature on fatty liver, mostly
indices like the Fatty Liver Index (TG, BMI, waist, GGT) and the NAFLD/HSI-type scores (ALT/AST, diabetes, sex).

## Structure
- **Linear terms (W0):** waist circumference +0.055/cm and BMI +0.06/unit (central and overall adiposity, the
  strongest predictors of CAP); height −0.015/cm and hip circumference −0.015/cm (at the same waist, a taller or
  more gluteal build means less visceral fat); male +0.35; diabetes diagnosis +0.5, borderline +0.35; uric acid
  +0.10/mg/dL; WBC +0.03 (low-grade inflammation); total bilirubin −0.25/mg/dL (low bilirubin goes with NAFLD).
- **Hidden layer (44 ReLU hinges):** piecewise-linear transforms of skewed labs. Each is flat below its first knot
  and above its last, so outliers can't dominate:
  - 0.9·ln(triglycerides), knots 40–600 mg/dL
  - 0.9·ln(ALT) − 0.6·ln(AST), so a high ALT/AST ratio counts toward steatosis
  - 0.35·ln(GGT)
  - 0.4·ln(serum glucose)
  - HbA1c: rises steeply from 4.8 to 6.5% (+0.8), then less, flat above 10%
  - age: rises to about 60 (+0.8 relative to age 12), dips slightly after 75. Adolescents score lower at the same
    adiposity.
- **Intercept:** set so that a typical participant (training medians) gets logit ≈ −0.55. That puts them a little
  below the cut-off, since about 40% of training participants are positive. This choice matters only for the
  accuracy, sensitivity and specificity at score > 0, not for AUROC.

## Sanity checks
These come from `test_profiles.py`, run with `python3 run.py test_profiles.py` on made-up profiles, not real data:
- lean young woman: −3.5
- median person: −0.6
- overweight man: −0.2
- obese adolescent: 0.0
- obese diabetic man with high TG and ALT: +4.3

`python3 check.py` passes.

## Why I expect it to work
CAP depends mostly on visceral adiposity, insulin resistance (TG, glucose, HbA1c, diabetes) and liver injury
(ALT, GGT). In published work, NHANES 2017–2020 CAP models with these variables reach AUROC ≈ 0.80–0.85. Using log
transforms for TG, ALT and GGT, as the FLI does, and capping extremes should keep the ranking robust. I can't
measure performance in this setting, so the exact weights are informed guesses. I expect the AUROC to be roughly in
the high 0.7s to low 0.8s.
