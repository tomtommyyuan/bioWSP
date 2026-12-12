# Hand-set model: liver stiffness >= 8 kPa from routine data

`weights.py` builds a score that works like a logistic regression. No weights were fitted. The hidden layer
(H = 51 ReLU units) has no learned interactions. Each unit reads one input and puts a hinge on it, and the hinges
together make two kinds of fixed transform:
- **clipped linear terms**, so that extreme or implausible values cannot dominate the score;
- **piecewise-linear log transforms** of the enzymes and triglycerides, flat outside the outermost knots.

All weights go to the `lsm_8_or_more` logit, and the other logit is 0, so the score is that logit.

## Contributions (logit scale, measured from a reference adult)
| Factor | Effect |
|---|---|
| Age | +0.012 / year |
| Male sex | +0.35 |
| Diabetes ("yes") / borderline | +0.75 / +0.30 |
| HbA1c, clipped to 5–10 % | +0.25 / % |
| BMI, clipped to 17–60 | +0.06 / kg/m² |
| Waist, clipped to 65–165 cm | +0.03 / cm (if waist is missing, the score treats it as the 100 cm reference) |
| AST, log, 12–400 U/L | +1.2 per log unit (doubling ≈ +0.83) |
| GGT, log, 8–800 | +0.5 per log unit |
| ALT, log, 8–300 | +0.2 per log unit |
| Triglycerides, log, 40–700 | +0.15 per log unit |
| Platelets | −0.003 per 10⁹/L over 150–450, plus a steeper −0.012 per 10⁹/L below 150 (down to 40) |
| Albumin, clipped to 2.5–5.2 | −0.5 / g/dL |
| Bilirubin, clipped to 0.6–3 | +0.25 / mg/dL |
| Globulin, clipped to 2–4.5 | +0.2 / g/dL |

The intercept gives the reference adult (age 50, BMI 28, waist 100 cm, normal labs) about an 8% risk, close to the
stated 10% share of positives.

## Why I expect it to work
- In the general U.S. population, most stiffness readings of 8 kPa or more come from metabolic liver disease
  (MASLD). Readings also run higher in people with obesity. So the strongest predictors should be adiposity
  (BMI and waist), diabetes and glycaemia; I weighted these accordingly.
- AST is the core of FIB-4, APRI and NFS and tracks liver injury and fibrosis. GGT and ALT add information about
  injury and fat in the liver.
- Low platelets, low albumin, high bilirubin and high globulin are the classic signs of advanced fibrosis or
  portal hypertension. They are rare but strong, so platelets get a steep extra slope below 150.
- Age and male sex raise both fibrosis risk and measured stiffness.
- Log scaling and clipping keep the ranking robust to outliers, which matters because the values are unprocessed.

## What I checked
`check.py` passes. On inputs I built by hand (`test_cases.py`), the score rises with each risk factor and stays
bounded at extreme values:
- lean healthy adult: −3.1
- obese adult with diabetes and mildly raised enzymes: +0.8
- cirrhosis-like profile: +0.7
- AST of 5000 U/L: +0.25 (the AST effect stops growing at 400 U/L)

None of this tests accuracy on real data. There was no data and no scoring before the hidden test, so how well
the model ranks real participants is unknown.
