# Hand-set model for CAP >= 274 dB/m

## What it does
`score = logits[1]` (logits[0] is always 0). It is an additive risk score in log-odds units:

| term | form | weight |
|---|---|---|
| waist circumference | linear | +0.055 per cm |
| hip circumference | linear | -0.020 per cm (at a fixed waist, more hip = less central fat) |
| BMI | piecewise linear, 15 to 60 kg/m² | 0 → +0.8 (25) → +1.6 (35) → +2.2 (45) → +2.6 |
| triglycerides | 0.80 · ln(TG), clamped to 30 to 800 mg/dL | |
| GGT | 0.45 · ln(GGT), clamped to 8 to 300 IU/L | |
| ALT | 0.90 · ln(ALT), clamped to 8 to 150 U/L | |
| AST | -0.70 · ln(AST), clamped to 10 to 150 U/L (with ALT this works like the ALT/AST ratio) | |
| HbA1c | piecewise, 4.8 to 10 % | 0 → +0.35 (5.7) → +0.70 (6.5) → +0.90 |
| serum glucose | piecewise, 80 to 200 mg/dL | up to +0.35 |
| age | piecewise | 12: 0, 20: +0.05, 40: +0.35, 60: +0.65, 80: +0.55 |
| uric acid | linear | +0.12 per mg/dL |
| male | | +0.25 |
| told diabetes / borderline | | +0.35 / +0.30 |

The log and saturating curves come from 53 ReLU hinge units, each looking at a single input. Every curve is flat
outside its knots, so extreme or implausible lab values (for example an ALT of 2000 in acute hepatitis) have a
capped effect. I set the bias so that a typical participant (the training medians in TASK.md) scores -0.4. About 40%
of participants are positive, so the score > 0 cut should fall near the 60th percentile.

## Why I expect it to work
- The core is the Fatty Liver Index (ln TG, ln GGT, BMI, waist). It is the best-validated non-invasive steatosis
  score and agrees with CAP in NHANES with an AUROC of about 0.80 to 0.83. Waist and BMI carry most of the signal.
- An ALT that is high relative to AST is the Hepatic Steatosis Index idea, and it adds information that GGT alone
  misses. A negative AST term keeps AST rises from fibrosis or alcohol from counting as fat.
- Insulin resistance (diabetes status, HbA1c, glucose) and hyperuricaemia are well-known independent correlates of
  NAFLD. Male sex and middle age raise prevalence at a given adiposity, and the effect of age levels off after about 60.
- I left out inputs with weak or unclear links to liver fat, such as blood counts and electrolytes, so they add no noise.
  Missing values are filled with normal defaults, which give a neutral contribution.

Expected test AUROC is roughly 0.80 to 0.84. I cannot verify this: I never saw the data, and I made no fits.
