# Final model: hand-set hinge early-warning score for sepsis

`weights.py` builds a one-hidden-layer model (H = 52). I set every weight by hand; nothing was fitted. The score is
`logit[1]`, and `logit[0]` stays 0.

## Structure
- **Hidden layer: 26 capped hinge terms, two ReLUs each.** Each term looks at one variable,
  `z = ±(x − threshold)/scale`, and adds `weight · min(relu(z), cap)`. That is built as `w·relu(z) − w·relu(z − cap)`.
  A risk term is zero inside the normal range and rises linearly once the value is abnormal. The cap stops extreme or
  erroneous values from taking over the ranking.
- **Linear part (W0, b):** a small bonus for each lab drawn *this hour* (missing indicator = 0). The largest is for
  lactate (+0.35), then WBC and the SOFA labs. The intercept is −4.3, so only clearly abnormal hours get score > 0.

## What the terms encode
- **Time in ICU (ICULOS):** the risk rises in three pieces (day 1, days 2–3, then a slow rise later). I expect this to
  be the strongest single predictor. In this dataset the share of positive hours goes up steadily with length of stay.
  A longer hospital stay before ICU admission (negative HospAdmTime) adds a little risk.
- **SIRS/qSOFA vital signs:** HR > 90, temperature > 37.5 or < 36.3 °C, respiratory rate > 20, MAP < 70, SBP < 100,
  SpO2 < 94 %, and FiO2 > 0.3 (oxygen or ventilator support, the respiratory part of SOFA).
- **Inflammation:** WBC > 12 or < 4.
- **Hypoperfusion and acid–base:** lactate > 1.8, low bicarbonate, low pH, negative base excess.
- **Organ dysfunction (the SOFA rise that defines the label):** platelets < 150, raised creatinine and BUN, total
  bilirubin > 1.2, prolonged PTT. Smaller terms cover hyperglycaemia, low haemoglobin and age over 45.
- **Lab workup:** a lactate or culture-type workup is ordered when clinicians suspect infection. Frequent labs also mark
  sicker patients, so labs drawn this hour add a small amount.

## Why I expect it to work
The label marks the hours from 6 hours before a Sepsis-3 onset onwards. Those hours are when SIRS signs, rising
lactate and new organ dysfunction show up and when clinicians start an infection workup, and the score tracks those
signals. The terms are monotone and capped, and their weights are similar in size, so the ranking comes from how many
signs agree rather than from one noisy variable. That should make it robust on unseen patients. Only the ranking
(AUROC) is scored, so the intercept only matters for the threshold-based numbers.

## Checks
- `python3 check.py` passes.
- `try_cases.py` scores a few made-up patients. A healthy patient in hour 3 scores −4.1. The same healthy patient at
  hour 60 scores −2.8. A septic picture (HR 115, temperature 38.9 °C, respiratory rate 26, MAP 62, WBC 17, lactate 3.5,
  low platelets, raised creatinine and BUN) scores +0.9.

There is no feedback in this setting, so none of this has been tested on real data and I can't predict the hidden-test
AUROC.
