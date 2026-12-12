# Hand-set model: liver stiffness >= 8 kPa from routine NHANES measurements

## What it does
The score is a sum of hand-chosen contributions, in rough log-odds units, all placed on `logits[1]`; `logits[0]` is 0.
It is an additive model with no interactions:

- **Linear terms (W0):** age +0.015/yr, male +0.25, told diabetes +0.7, told borderline +0.25, uric acid +0.05 per mg/dL,
  MCV +0.01 per fL.
- **Piecewise-linear terms (hidden layer, H = 61):** each one is built from ReLU hinges at fixed knots. It is flat
  below the first knot and above the last, so extreme or bad values level off and cannot take over the score.
  - Liver injury, roughly log-shaped: AST (1.1·ln(AST/25), the largest of these), GGT (0.55·ln), ALT (0.35·ln).
  - Fibrosis and portal hypertension: low platelets (1.1·ln(250/plt), small negative tail up to 400), low albumin
    (+1.2 at 3.0 g/dL), raised bilirubin, ALP, globulin and RDW.
  - Metabolic and fatty liver disease, the main cause of stiff livers in U.S. adults: waist circumference (the
    largest single term, up to +2.6 at 145 cm), extra weight for BMI over 30 (+1.0 at BMI 50), HbA1c (up to +1.0),
    serum and fasting glucose, triglycerides.
- The bias is set so a typical adult scores below 0. Only the ranking affects AUROC, so the bias matters only for the
  accuracy-type numbers.

## Why I expect it to work
- In NHANES, liver stiffness of 8 kPa or more mostly reflects fatty liver disease linked to obesity and diabetes,
  plus some readings raised by obesity itself. Published NHANES elastography analyses consistently find waist or BMI,
  diabetes or HbA1c, GGT, AST/ALT and male sex to be independent predictors. Age and low platelets carry the FIB-4
  signal, and albumin and bilirubin mark advanced disease.
- FIB-4 alone does only moderately well against elastography in population samples. This model adds the adiposity and
  diabetes signal and the GGT signal, which should rank people better.
- Log-shaped transforms with caps make it robust to the heavy-tailed enzyme values that NHANES releases without
  cleaning. Measurements that were not made take healthy default values, which give a contribution of about 0, so
  missing data adds no false signal.

## Caveats
I chose the weights from published associations; nothing was fitted. Overlapping predictors (waist and BMI; HbA1c,
glucose and diabetes status) were each given less weight to limit double counting. The cutoff at score > 0 is a
rough guess, so the predicted-positive share may differ from the true 12%.
